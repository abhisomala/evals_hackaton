#!/usr/bin/env python3
"""Generation pipeline (Person B) for the Locked-Take Direction benchmark.

For every model x clip in data/tasks.json, runs the director's notes round by round and
writes one take per round. Each round is conditioned on the full note history (every prior
instruction plus the new one), and on the previous take where the vendor API supports it.

Output contract (see generation/spec.md):
    generation/outputs/<model_id>/<clip_id>/round_<n>.wav
    generation/outputs/<model_id>/<clip_id>/generation_log.json

Usage:
    python generation/generate.py                     # all Tier 1 models, all clips
    python generation/generate.py --models eleven_v3  # one model
    python generation/generate.py --dry-run           # print what would be sent, no API calls
    python generation/generate.py --force             # regenerate clips that are already complete

API keys come from the environment (or a repo-root .env): ELEVENLABS_API_KEY,
OPENAI_API_KEY.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

GEN_DIR = Path(__file__).resolve().parent
REPO_ROOT = GEN_DIR.parent
DEFAULT_TASKS = REPO_ROOT / "data" / "tasks.json"
DEFAULT_OUTPUT = GEN_DIR / "outputs"
LINES_FILE = GEN_DIR / "lines.json"

HTTP_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRIES = 4


class PipelineError(RuntimeError):
    """A problem that should stop the run before (or instead of) spending API calls."""


# --------------------------------------------------------------------------------------
# The spoken line. tasks.json has no transcript field and its schema is frozen, so the line
# comes from generation/lines.json (clip_id -> text) or is decoded from the dataset filename:
# both RAVDESS and CREMA-D speak a fixed set of sentences encoded in the filename.
# --------------------------------------------------------------------------------------
RAVDESS_STATEMENTS = {
    "01": "Kids are talking by the door.",
    "02": "Dogs are sitting by the door.",
}
CREMAD_SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
RAVDESS_NAME = re.compile(r"\d{2}-\d{2}-\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}")
CREMAD_NAME = re.compile(r"\d{4}_([A-Z]{3})_[A-Z]{3}_[A-Z]{2}")


def load_line_overrides() -> dict[str, str]:
    if not LINES_FILE.exists():
        return {}
    data = json.loads(LINES_FILE.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def resolve_line(task: dict, overrides: dict[str, str]) -> tuple[str, str]:
    """Return (line_text, where_it_came_from) for a clip, or raise PipelineError."""
    clip_id = task["clip_id"]
    if clip_id in overrides:
        return overrides[clip_id], "generation/lines.json"
    stem = Path(task.get("source_file", "")).stem
    if m := RAVDESS_NAME.fullmatch(stem):
        if m.group(1) in RAVDESS_STATEMENTS:
            return RAVDESS_STATEMENTS[m.group(1)], f"RAVDESS filename code {m.group(1)}"
    if m := CREMAD_NAME.fullmatch(stem):
        if m.group(1) in CREMAD_SENTENCES:
            return CREMAD_SENTENCES[m.group(1)], f"CREMA-D filename code {m.group(1)}"
    raise PipelineError(
        f"No spoken line for clip '{clip_id}': add it to {LINES_FILE.relative_to(REPO_ROOT)} "
        f"or use a dataset filename the script can decode (source_file={task.get('source_file')!r})."
    )


# --------------------------------------------------------------------------------------
# Turning the note history into vendor input.
# --------------------------------------------------------------------------------------
def compose_direction(prior: list[str], current: str, target_duration_sec: float | None) -> str:
    """Plain-English direction for models that take free-text instructions (OpenAI).

    Every model that accepts text gets this exact same text, so the comparison is fair.
    """
    notes = prior + [current]
    parts = [
        "You are re-recording a single line of dialogue to a locked picture (ADR).",
        "Apply all of the director's notes below at the same time. Each new note adds to the "
        "earlier ones; it does not replace them.",
    ]
    for i, note in enumerate(notes, 1):
        suffix = " (newest)" if i == len(notes) and len(notes) > 1 else ""
        parts.append(f"Note {i}{suffix}: {note}")
    if target_duration_sec:
        parts.append(
            f"The take must last about {target_duration_sec:.1f} seconds so it fits the "
            "actor's mouth movements on screen."
        )
    return "\n".join(parts)


# ElevenLabs v3 has no free-text instruction field. Its structured control paths are inline
# audio tags (emotion/delivery) and voice_settings.speed (pace: v3 has no pacing tags and no
# SSML breaks). Notes are mapped onto those with the two lexicons below. A note that matches
# neither stops the run during preflight rather than silently giving ElevenLabs an empty
# direction: extend the lexicons when Person A's real notes land.
ELEVENLABS_TAG_LEXICON: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bang(er|ry|rier|rily)\b", re.I), "angry"),
    (re.compile(r"\b(quiet(er|ly|ness)?|soft(er|ly)?|hushed)\b", re.I), "quietly"),
    (re.compile(r"\bwhisper", re.I), "whispers"),
    (re.compile(r"\b(loud(er|ly)?|shout(ing)?|yell(ing)?)\b", re.I), "shouting"),
    (re.compile(r"\bhesita(nt|nce|nt|tion|ting|te)\b|\bunsure\b", re.I), "hesitant"),
    (re.compile(r"\bwarm(th|er|ly)?\b", re.I), "warmly"),
    (re.compile(r"\b(sad(der|ly|ness)?|sorrow(ful)?)\b", re.I), "sad"),
    (re.compile(r"\b(happ(y|ier|ily)|cheerful(ly)?|joy(ful)?)\b", re.I), "happy"),
    (re.compile(r"\b(excited(ly)?|excitement)\b", re.I), "excited"),
    (re.compile(r"\b(nervous(ly)?|anxious(ly)?)\b", re.I), "nervous"),
    (re.compile(r"\b(scared|afraid|fear(ful)?)\b", re.I), "fearful"),
    (re.compile(r"\b(calm(er|ly)?)\b", re.I), "calm"),
    (re.compile(r"\b(sarcas(m|tic|tically))\b", re.I), "sarcastic"),
    (re.compile(r"\b(tired|exhausted|weary)\b", re.I), "tired"),
    (re.compile(r"\bdisgust(ed)?\b", re.I), "disgusted"),
    (re.compile(r"\bsurpris(ed|e)\b", re.I), "surprised"),
]


# voice_settings.speed accepts 0.7-1.2 (1.0 = normal).
ELEVENLABS_PACE_LEXICON: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\b(slow(er|ly)?|slow down)\b", re.I), 0.85),
    (re.compile(r"\b(fast(er)?|quick(er|ly)?|pick up the pace|speed up)\b", re.I), 1.15),
]


def note_to_controls(note: str) -> tuple[list[str], float | None]:
    tags = [tag for pattern, tag in ELEVENLABS_TAG_LEXICON if pattern.search(note)]
    speeds = [speed for pattern, speed in ELEVENLABS_PACE_LEXICON if pattern.search(note)]
    return tags, (speeds[-1] if speeds else None)


def notes_to_controls(notes: list[str]) -> tuple[list[str], float | None]:
    """Cumulative, de-duplicated tags for all notes so far, and the most recent pace note."""
    tags: list[str] = []
    speed: float | None = None
    for note in notes:
        found, note_speed = note_to_controls(note)
        for tag in found:
            if tag not in tags:
                tags.append(tag)
        if note_speed is not None:
            speed = note_speed
    return tags, speed


# --------------------------------------------------------------------------------------
# Audio helpers. Everything is written as 16-bit PCM mono WAV.
# --------------------------------------------------------------------------------------
@dataclass
class Audio:
    pcm: bytes
    sample_rate: int
    channels: int = 1
    sample_width: int = 2

    @property
    def duration_sec(self) -> float:
        return len(self.pcm) / (self.sample_rate * self.channels * self.sample_width)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".wav.tmp")
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(self.channels)
            w.setsampwidth(self.sample_width)
            w.setframerate(self.sample_rate)
            w.writeframes(self.pcm)
        tmp.replace(path)


def audio_from_wav_bytes(data: bytes) -> Audio:
    with wave.open(io.BytesIO(data), "rb") as w:
        return Audio(w.readframes(w.getnframes()), w.getframerate(), w.getnchannels(), w.getsampwidth())


# --------------------------------------------------------------------------------------
# HTTP with retries.
# --------------------------------------------------------------------------------------
def post_with_retries(client: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.post(url, **kwargs)
        except httpx.TransportError as exc:
            if attempt == MAX_RETRIES:
                raise PipelineError(f"POST {url} failed after {attempt + 1} tries: {exc}") from exc
            time.sleep(2**attempt)
            continue
        if resp.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
            time.sleep(float(resp.headers.get("retry-after", 2**attempt)))
            continue
        if resp.is_error:
            raise PipelineError(f"POST {url} -> HTTP {resp.status_code}: {resp.text[:500]}")
        return resp
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------------------
# Backends. Each turns one round's request into (audio, api_params, state for next round).
# api_params is exactly what is logged: everything sent except credentials.
# --------------------------------------------------------------------------------------
@dataclass
class RoundRequest:
    clip_id: str
    round_num: int
    line: str
    instruction: str
    prior_instructions: list[str]
    prior_audio_path: str | None
    target_duration_sec: float | None
    state: dict[str, Any] = field(default_factory=dict)  # backend-specific carry-over between rounds


@dataclass
class RoundResult:
    audio: Audio | None  # None in dry-run
    api_params: dict[str, Any]
    prior_audio: dict[str, Any]  # how (or whether) the previous take was used
    state: dict[str, Any]


class Backend:
    model_id: str
    env_key: str

    def __init__(self, client: httpx.Client | None):
        self.client = client

    @property
    def api_key(self) -> str:
        return os.environ[self.env_key]

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (api_params, prior_audio_info) without calling the API."""
        raise NotImplementedError

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        """Call the API with api_params; return (audio, state for the next round)."""
        raise NotImplementedError

    def preflight(self, tasks: list[dict]) -> list[str]:
        """Problems that would make this backend fail; checked before any API call."""
        return []

    def run(self, req: RoundRequest, dry_run: bool) -> RoundResult:
        api_params, prior_audio = self.build(req)
        if dry_run:
            return RoundResult(None, api_params, prior_audio, req.state)
        audio, state = self.call(req, api_params)
        return RoundResult(audio, api_params, prior_audio, state)


class ElevenLabsV3(Backend):
    model_id = "eleven_v3"
    env_key = "ELEVENLABS_API_KEY"
    url = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    # Premade voice, available on every account. Override with ELEVENLABS_VOICE_ID.
    default_voice_id = "JBFqnCBsd6RMkjVDRZzb"
    # WAV, not raw PCM: the docs don't state PCM bit depth or channels, a WAV header does.
    # 44.1 kHz needs the Pro tier, so stay at 24 kHz on Creator.
    output_format = "wav_24000"
    stability = 0.5  # API default

    def preflight(self, tasks: list[dict]) -> list[str]:
        problems = []
        for task in tasks:
            for rnd in task["rounds"]:
                tags, speed = note_to_controls(rnd["instruction"])
                if not tags and speed is None:
                    problems.append(
                        f"eleven_v3: note for {task['clip_id']} round {rnd['round']} maps to no audio tag "
                        f"or pace: {rnd['instruction']!r}. Add a pattern to ELEVENLABS_TAG_LEXICON "
                        "or ELEVENLABS_PACE_LEXICON."
                    )
        return problems

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        tags, speed = notes_to_controls(req.prior_instructions + [req.instruction])
        text = " ".join([f"[{t}]" for t in tags] + [req.line])
        voice_settings: dict[str, Any] = {"stability": self.stability}
        if speed is not None:
            voice_settings["speed"] = speed
        voice_id = os.environ.get("ELEVENLABS_VOICE_ID", self.default_voice_id)
        api_params = {
            "endpoint": self.url.format(voice_id=voice_id),
            "query": {"output_format": self.output_format},
            "body": {
                "text": text,
                "model_id": "eleven_v3",
                "voice_settings": voice_settings,
            },
            "direction_channel": "inline audio tags + voice_settings.speed (cumulative over all notes)",
            "target_duration_sent": False,
        }
        prior_audio = {
            "path": req.prior_audio_path,
            "used": False,
            "how": "eleven_v3 text-to-speech takes no reference audio; note history is sent as tags",
        }
        return api_params, prior_audio

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        resp = post_with_retries(
            self.client,
            api_params["endpoint"],
            params=api_params["query"],
            headers={"xi-api-key": self.api_key},
            json=api_params["body"],
        )
        return audio_from_wav_bytes(resp.content), {}


class OpenAIMiniTTS(Backend):
    model_id = "gpt-4o-mini-tts"
    env_key = "OPENAI_API_KEY"
    url = "https://api.openai.com/v1/audio/speech"
    default_voice = "marin"  # OpenAI's recommended voice; override with OPENAI_TTS_VOICE
    sample_rate = 24000  # response_format "pcm": raw 24 kHz 16-bit little-endian mono

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        api_params = {
            "endpoint": self.url,
            "body": {
                "model": "gpt-4o-mini-tts",
                "input": req.line,
                "voice": os.environ.get("OPENAI_TTS_VOICE", self.default_voice),
                "instructions": compose_direction(
                    req.prior_instructions, req.instruction, req.target_duration_sec
                ),
                # pcm rather than wav: OpenAI's streamed wav header carries no real data length.
                "response_format": "pcm",
            },
            "direction_channel": "instructions field (full note history)",
            "target_duration_sent": bool(req.target_duration_sec),
        }
        prior_audio = {
            "path": req.prior_audio_path,
            "used": False,
            "how": "audio/speech takes no reference audio; note history is sent in instructions",
        }
        return api_params, prior_audio

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        resp = post_with_retries(
            self.client,
            api_params["endpoint"],
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=api_params["body"],
        )
        return Audio(resp.content, self.sample_rate), {}


BACKENDS: dict[str, type[Backend]] = {
    b.model_id: b for b in (ElevenLabsV3, OpenAIMiniTTS)
}
# Hume Octave was in Tier 1 but was dropped: no credits.
TIER1 = ["eleven_v3", "gpt-4o-mini-tts"]


# --------------------------------------------------------------------------------------
# Pipeline.
# --------------------------------------------------------------------------------------
def load_tasks(tasks_json_path: str | Path) -> list[dict]:
    data = json.loads(Path(tasks_json_path).read_text())
    tasks = data["tasks"]
    seen = set()
    for task in tasks:
        cid = task["clip_id"]
        if cid in seen:
            raise PipelineError(f"Duplicate clip_id in tasks.json: {cid}")
        seen.add(cid)
        task["rounds"] = sorted(task["rounds"], key=lambda r: r["round"])
        nums = [r["round"] for r in task["rounds"]]
        if nums != list(range(1, len(nums) + 1)):
            raise PipelineError(f"{cid}: rounds must be numbered 1..n with no gaps, got {nums}")
    return tasks


def generate_round(
    backend: Backend,
    clip_id: str,
    round_num: int,
    instruction: str,
    prior_instructions: list[str],
    prior_audio_path: str | None,
    *,
    line: str,
    target_duration_sec: float | None,
    clip_dir: Path,
    state: dict[str, Any],
    dry_run: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Generate one round for one model and clip.

    Sends the full note history (prior_instructions + instruction), plus the previous take
    where the vendor supports it. Returns (wav_path, log_entry, state for the next round).
    """
    req = RoundRequest(
        clip_id=clip_id,
        round_num=round_num,
        line=line,
        instruction=instruction,
        prior_instructions=list(prior_instructions),
        prior_audio_path=prior_audio_path,
        target_duration_sec=target_duration_sec,
        state=state,
    )
    result = backend.run(req, dry_run)
    wav_path = clip_dir / f"round_{round_num}.wav"
    if result.audio is not None:
        if not result.audio.pcm:
            raise PipelineError(f"{backend.model_id}/{clip_id} round {round_num}: API returned no audio")
        result.audio.write(wav_path)
    entry = {
        "round": round_num,
        "instruction": instruction,
        "prior_instructions": list(prior_instructions),
        "api_params": result.api_params,
        "model_id": backend.model_id,
        "line": line,
        "prior_audio": result.prior_audio,
        "output": str(wav_path.relative_to(REPO_ROOT)) if wav_path.is_relative_to(REPO_ROOT) else str(wav_path),
        "duration_sec": round(result.audio.duration_sec, 3) if result.audio else None,
        "target_duration_sec": target_duration_sec,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return str(wav_path), entry, result.state


def clip_is_complete(clip_dir: Path, n_rounds: int) -> bool:
    log_path = clip_dir / "generation_log.json"
    if not log_path.exists():
        return False
    try:
        logged = [e["round"] for e in json.loads(log_path.read_text())]
    except (ValueError, KeyError, TypeError):
        return False
    return logged == list(range(1, n_rounds + 1)) and all(
        (clip_dir / f"round_{n}.wav").exists() for n in range(1, n_rounds + 1)
    )


def run_clip(backend: Backend, task: dict, line: str, output_dir: Path, *, dry_run: bool) -> None:
    clip_id = task["clip_id"]
    clip_dir = output_dir / backend.model_id / clip_id
    if not dry_run:
        # A clip's rounds are one chain: never mix takes from an earlier run with new ones.
        for old in [*clip_dir.glob("round_*.wav"), clip_dir / "generation_log.json"]:
            old.unlink(missing_ok=True)
    log: list[dict] = []
    prior_instructions: list[str] = []
    prior_audio_path: str | None = None
    state: dict[str, Any] = {}
    for rnd in task["rounds"]:
        wav_path, entry, state = generate_round(
            backend,
            clip_id,
            rnd["round"],
            rnd["instruction"],
            prior_instructions,
            prior_audio_path,
            line=line,
            target_duration_sec=task.get("original_duration_sec"),
            clip_dir=clip_dir,
            state=state,
            dry_run=dry_run,
        )
        log.append(entry)
        if dry_run:
            print(json.dumps(entry, indent=2))
        else:
            # Rewrite the log after every round so a failure mid-clip still leaves a record.
            (clip_dir / "generation_log.json").write_text(json.dumps(log, indent=2) + "\n")
            print(
                f"  {backend.model_id}/{clip_id} round {rnd['round']}: "
                f"{entry['duration_sec']:.2f}s (target {entry['target_duration_sec']}s)"
            )
        prior_instructions.append(rnd["instruction"])
        prior_audio_path = wav_path


def run_all_tasks(
    tasks_json_path: str | Path,
    output_dir: str | Path,
    model_ids: list[str],
    *,
    clip_ids: list[str] | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Run every model x clip x round in order. Returns the number of clips that failed."""
    output_dir = Path(output_dir)
    tasks = load_tasks(tasks_json_path)
    if clip_ids:
        unknown = set(clip_ids) - {t["clip_id"] for t in tasks}
        if unknown:
            raise PipelineError(f"Unknown clip_id(s): {sorted(unknown)}")
        tasks = [t for t in tasks if t["clip_id"] in clip_ids]
    unknown_models = [m for m in model_ids if m not in BACKENDS]
    if unknown_models:
        raise PipelineError(f"Unknown model_id(s): {unknown_models}. Known: {list(BACKENDS)}")

    # Preflight: find every problem before spending a single API call.
    overrides = load_line_overrides()
    problems: list[str] = []
    lines: dict[str, str] = {}
    for task in tasks:
        try:
            lines[task["clip_id"]], _ = resolve_line(task, overrides)
        except PipelineError as exc:
            problems.append(str(exc))
        if len(task["rounds"]) != 3:
            print(f"warning: {task['clip_id']} has {len(task['rounds'])} rounds, spec expects 3", file=sys.stderr)
    client = None if dry_run else httpx.Client(timeout=HTTP_TIMEOUT)
    backends = [BACKENDS[m](client) for m in model_ids]
    for backend in backends:
        problems += backend.preflight(tasks)
        if not dry_run and not os.environ.get(backend.env_key):
            problems.append(f"{backend.model_id}: {backend.env_key} is not set")
    if problems:
        raise PipelineError("Preflight failed:\n  - " + "\n  - ".join(problems))

    failures: list[str] = []
    try:
        for backend in backends:
            print(f"== {backend.model_id}")
            for task in tasks:
                clip_dir = output_dir / backend.model_id / task["clip_id"]
                if not dry_run and not force and clip_is_complete(clip_dir, len(task["rounds"])):
                    print(f"  {backend.model_id}/{task['clip_id']}: complete, skipping (use --force to redo)")
                    continue
                try:
                    run_clip(backend, task, lines[task["clip_id"]], output_dir, dry_run=dry_run)
                except (PipelineError, KeyError, ValueError, wave.Error) as exc:
                    # One clip failing shouldn't stop the other models; report it loudly at the end.
                    failures.append(f"{backend.model_id}/{task['clip_id']}: {exc}")
                    print(f"  FAILED {backend.model_id}/{task['clip_id']}: {exc}", file=sys.stderr)
    finally:
        if client:
            client.close()

    if failures:
        print(f"\n{len(failures)} clip(s) failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
    return len(failures)


def load_dotenv_if_present() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("warning: .env found but python-dotenv is not installed; ignoring it", file=sys.stderr)
        return
    load_dotenv(env_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS), help="path to tasks.json")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="where outputs/<model_id>/... go")
    parser.add_argument("--models", nargs="+", default=TIER1, help=f"model_ids to run (default: {' '.join(TIER1)})")
    parser.add_argument("--clips", nargs="+", help="only these clip_ids (default: all in tasks.json)")
    parser.add_argument("--dry-run", action="store_true", help="print what would be sent; no API calls, no files")
    parser.add_argument("--force", action="store_true", help="regenerate clips that already have all rounds")
    args = parser.parse_args(argv)

    load_dotenv_if_present()
    try:
        failed = run_all_tasks(
            args.tasks, args.output_dir, args.models,
            clip_ids=args.clips, dry_run=args.dry_run, force=args.force,
        )
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
