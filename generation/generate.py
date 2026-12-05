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
OPENAI_API_KEY, and AI_GATEWAY_API_KEY for gemini-tts.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import sys
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

GEN_DIR = Path(__file__).resolve().parent
if str(GEN_DIR) not in sys.path:  # sibling modules (step_audio_config) also under `python -m`
    sys.path.insert(0, str(GEN_DIR))
REPO_ROOT = GEN_DIR.parent
DEFAULT_TASKS = REPO_ROOT / "data" / "tasks.json"
DEFAULT_OUTPUT = GEN_DIR / "outputs"

HTTP_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRIES = 4
MAX_RETRY_DELAY_SEC = 60.0


class PipelineError(RuntimeError):
    """A problem that should stop the run before (or instead of) spending API calls."""


# --------------------------------------------------------------------------------------
# The spoken line comes from each task's `script` field in tasks.json (owned by Person A).
# --------------------------------------------------------------------------------------
def task_script(task: dict) -> str:
    script = task.get("script")
    if not isinstance(script, str) or not script.strip():
        raise PipelineError(f"Clip '{task['clip_id']}' has no `script` in tasks.json (the line to speak).")
    return script.strip()


# --------------------------------------------------------------------------------------
# Turning the note history into vendor input.
# --------------------------------------------------------------------------------------
def round_note(rnd: dict) -> str:
    """The note this round adds.

    tasks.json's `instruction` is cumulative (every note so far, as one text) and `note_only`
    is the newest note alone. The pipeline keeps the note history itself (prior_instructions),
    so it uses `note_only`; falling back to `instruction` for tasks without it (older schema,
    where `instruction` was the newest note only).
    """
    return rnd.get("note_only") or rnd["instruction"]


def note_style(task: dict) -> str:
    """'director' (scene notes the model must interpret) or 'literal' (plain-language notes)."""
    return task.get("track") or task["rounds"][0].get("note_style") or "literal"


# Director notes are scene descriptions ("The music in the car is blasting"). Models with no
# free-text input (ElevenLabs, Step-Audio-EditX) can't take them, and ElevenLabs reads them
# aloud if sent as tags, so for those models the pipeline does the interpreting: each director
# round's expected trait (tasks.json `expected_new_traits`) becomes the plain note below,
# which then goes through the same lexicons as the literal track. Their director-track scores
# therefore measure execution, not interpretation; the writeup must say so.
DIRECTOR_TRAIT_NOTES = {
    "lower_pitch": "Lower your pitch.",
    "higher_pitch": "Raise your pitch.",
    "louder": "Louder.",
    "quieter": "Quieter.",
}


def trait_note(trait: str) -> str:
    if trait.startswith("pause_after_"):
        return f"Pause after '{trait.removeprefix('pause_after_')}'."
    if trait not in DIRECTOR_TRAIT_NOTES:
        raise PipelineError(f"no plain note for director trait {trait!r}: add it to DIRECTOR_TRAIT_NOTES")
    return DIRECTOR_TRAIT_NOTES[trait]


def interpreted_note(rnd: dict) -> str:
    """A director round's note as the plain note its expected trait stands for."""
    return " ".join(trait_note(t) for t in rnd["expected_new_traits"])


def interpreted_task(task: dict) -> dict:
    """A director task with each round's note replaced by its interpreted plain note."""
    if note_style(task) != "director":
        return task
    return {**task, "rounds": [{**r, "note_only": interpreted_note(r)} for r in task["rounds"]]}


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
# audio tags (emotion, delivery, pitch, volume), voice_settings.speed (pace: v3 has no pacing
# tags and no SSML breaks), and the text itself ("..." after a word for a pause, as the v3
# docs recommend). Notes are mapped onto those with the lexicons below:
#   - Notes are applied in order. A negated mention ("less angry", "don't shout") removes
#     that tag or resets the pace; it never adds it.
#   - A later tag replaces earlier tags it contradicts (TAG_CONFLICTS), so "quieter" then
#     "louder" ends as [shouting], not [quietly] [shouting]. The last pace note wins.
#   - A pause note ("add a short pause after 'way'") inserts "..." after that word in the line.
#   - NEUTRAL_PATTERNS ("same volume and pace", "still finish on time") need no control but
#     count as understood.
# A note that matches no lexicon stops the run during preflight rather than silently
# giving ElevenLabs an empty direction: extend the lexicons when Person A's real notes land.
ELEVENLABS_TAG_LEXICON: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bang(er|ry|rier|rily)\b", re.I), "angry"),
    (re.compile(
        r"\b(quiet(er|ly|ness)?|soft(er|ly)?|hushed)\b|sleeping in the next room"
        r"|\bvolume down\b|\b(lower|drop|reduc)\w* (the |your )?volume\b", re.I), "quietly"),
    (re.compile(r"\bwhisper", re.I), "whispers"),
    (re.compile(
        r"\b(loud(er|ly)?|project(ing)?|extra volume)\b"
        r"|\b(rais|increas|boost)\w* (the |your )?volume\b|\bvolume up\b", re.I), "projecting loudly"),
    (re.compile(r"\b(shout(ing)?|yell(ing)?)\b", re.I), "shouting"),
    # v3 has no pitch setting; its docs recommend descriptive tags for voice quality.
    (re.compile(
        r"\b(lift|rais)\w* (the |your )?pitch|\bpitch\w* (it |your voice )?(a bit |slightly )?(higher|up)\b"
        r"|\bhigher (in )?pitch\b|\bup in pitch\b",
        re.I), "higher pitch"),
    (re.compile(
        r"\b(drop|lower)\w* (the |your )?pitch|\bpitch\w* (it |your voice )?(a bit |slightly )?(lower|down)\b"
        r"|\blower (in )?pitch\b|\bdown in pitch\b|\bdeeper\b|\bvoice down lower\b",
        re.I), "lower, deeper voice"),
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


# Tags that can't hold at the same time; a newer one removes the older ones it lists.
_CONFLICT_GROUPS = [
    ({"quietly", "whispers"}, {"shouting", "projecting loudly"}),
    ({"higher pitch"}, {"lower, deeper voice"}),
    ({"happy"}, {"sad"}),
    ({"calm"}, {"angry", "nervous", "excited", "fearful"}),
]
TAG_CONFLICTS: dict[str, set[str]] = {}
for _a, _b in _CONFLICT_GROUPS:
    for _t in _a:
        TAG_CONFLICTS.setdefault(_t, set()).update(_b)
    for _t in _b:
        TAG_CONFLICTS.setdefault(_t, set()).update(_a)

# Words that flip the meaning of a trait mentioned right after them in the same clause.
# Counted, so a double negative ("don't lose the anger") reads as keeping it. A word that is
# itself part of a matched instruction doesn't count: in "Drop the pitch deeper", "drop"
# belongs to "drop the pitch", so it doesn't cancel "deeper".
NEGATORS = {
    "not", "no", "never", "don't", "dont", "doesn't", "isn't", "less", "without",
    "stop", "lose", "drop", "fewer",
}
NEGATION_WINDOW = 4  # words before the trait that are checked
_CLAUSE_SPLIT = re.compile(r"[,.;:!?]|\bbut\b|\band\b", re.I)

# "Add a short pause after 'way'", "Hold for a moment after 'think'", "Keep the pause after 'stop'".
# The quoted word may contain an apostrophe ("after 'doctor's'"); curly quotes are accepted.
PAUSE_PATTERN = re.compile(
    r"\b(pause|hold|beat|gap|break)\b[^'\u2018\u2019\"\u201c\u201d]*?\bafter\s+['\u2018\"\u201c]"
    r"((?:[^'\u2019\"\u201d]|['\u2019](?=\w))+)['\u2019\"\u201d]",
    re.I,
)
PAUSE_MARK = "..."

# Notes (or parts of notes) that ask for no change; matched so preflight doesn't flag them.
NEUTRAL_PATTERNS = [
    re.compile(r"\bsame (volume|pace|tone)\b", re.I),
    re.compile(r"\bfinish (the line )?on time\b|\bend at the same time\b", re.I),
]


def _clause_spans(note: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in _CLAUSE_SPLIT.finditer(note):
        spans.append((last, m.start()))
        last = m.end()
    spans.append((last, len(note)))
    return spans


def _negated(clause: str, start: int, covered: list[tuple[int, int]] = ()) -> bool:
    """Odd number of NEGATORS in the few words before `start`, ignoring `covered` spans."""
    prefix = list(clause[:start])
    for a, b in covered:
        for i in range(a, min(b, start)):
            prefix[i] = " "
    words = re.findall(r"[a-z'\u2019]+", "".join(prefix).lower().replace("\u2019", "'"))[-NEGATION_WINDOW:]
    return sum(w in NEGATORS for w in words) % 2 == 1


def note_to_actions(note: str) -> list[tuple[str, str, Any]]:
    """Ordered actions for one note.

    ("add"|"remove", "tag", name), ("set"|"unset", "speed", value), ("add"|"remove", "pause",
    word), or ("none", "neutral", None) for a part that asks for no change. "unset" speed
    cancels only that pace ("don't slow down" undoes a slow-down, not an earlier speed-up).
    """
    # Pauses first, on the whole note: the quoted word must not be split into clauses.
    pause_matches = list(PAUSE_PATTERN.finditer(note))
    # Collect every match per clause first, so negation can ignore words that belong to a match.
    raw: list[tuple[int, int, int, str, Any]] = []  # (note_pos, clause_start, clause_end, kind, payload)
    for start, end in _clause_spans(note):
        clause = note[start:end]
        for pattern, tag in ELEVENLABS_TAG_LEXICON:
            raw += [(start + m.start(), start, start + m.end(), "tag", tag) for m in pattern.finditer(clause)]
        for pattern, speed in ELEVENLABS_PACE_LEXICON:
            raw += [(start + m.start(), start, start + m.end(), "speed", speed) for m in pattern.finditer(clause)]
        for pattern in NEUTRAL_PATTERNS:
            raw += [(start + m.start(), start, start + m.end(), "neutral", None) for m in pattern.finditer(clause)]
    covered = [(pos, end) for pos, _, end, _, _ in raw] + [m.span() for m in pause_matches]

    def clause_start_of(pos: int) -> int:
        return max((b.end() for b in _CLAUSE_SPLIT.finditer(note, 0, pos)), default=0)

    def negated(pos: int) -> bool:
        cs = clause_start_of(pos)
        local = [(a - cs, b - cs) for a, b in covered if b > cs and a < pos]
        return _negated(note[cs:], pos - cs, local)

    found: list[tuple[int, tuple[str, str, Any]]] = []
    for m in pause_matches:
        found.append((m.start(), ("remove" if negated(m.start()) else "add", "pause", m.group(2))))
    for pos, _, _, kind, payload in raw:
        if kind == "neutral":
            found.append((pos, ("none", "neutral", None)))
        elif kind == "tag":
            found.append((pos, ("remove" if negated(pos) else "add", "tag", payload)))
        else:
            found.append((pos, ("unset" if negated(pos) else "set", "speed", payload)))
    return [action for _, action in sorted(found, key=lambda x: x[0])]


def insert_pauses(line: str, words: list[str]) -> str:
    """Put PAUSE_MARK after the first occurrence of each word (keeping its punctuation)."""
    for word in words:
        # A straight or curly apostrophe in the word matches either one in the line.
        body = re.escape(word.replace("\u2019", "'")).replace("'", "['\u2019]")
        m = re.search(rf"(?<![\w'\u2019]){body}(?![\w'\u2019])[,;:]?", line, re.I)
        if not m:
            raise PipelineError(f"pause word {word!r} is not in the line {line!r}")
        line = line[: m.end()] + PAUSE_MARK + line[m.end():]
    return line


@dataclass
class ElevenControls:
    tags: list[str] = field(default_factory=list)
    speed: float | None = None
    dropped: list[str] = field(default_factory=list)  # tags removed by later notes
    pauses: list[str] = field(default_factory=list)  # words to pause after

    def apply(self, note: str) -> bool:
        """Apply one note. Returns False if it did nothing at all.

        A note "does something" if it adds or restates a tag, pause or pace, removes something
        that was there, or is explicitly neutral ("same volume and pace"). A note that only
        cancels things never asked for ("less loud" as the first note) does nothing.
        """
        effective = False
        for op, kind, value in note_to_actions(note):
            if kind == "neutral":
                effective = True
            elif kind == "speed":
                if op == "set":
                    self.speed, effective = value, True
                elif self.speed == value:  # "don't slow down" cancels only a slow-down
                    self.speed, effective = None, True
            elif kind == "pause":
                present = [w for w in self.pauses if w.lower() == value.lower()]
                if op == "add":
                    if not present:
                        self.pauses.append(value)
                    effective = True
                elif present:
                    self.pauses = [w for w in self.pauses if w.lower() != value.lower()]
                    effective = True
            elif op == "remove":
                effective |= self._drop(value)
            else:
                for other in TAG_CONFLICTS.get(value, ()):
                    self._drop(other)
                if value not in self.tags:
                    self.tags.append(value)
                effective = True
        return effective

    def _drop(self, tag: str) -> bool:
        if tag not in self.tags:
            return False
        self.tags.remove(tag)
        self.dropped.append(tag)
        return True


def notes_to_controls(notes: list[str]) -> ElevenControls:
    """Apply every note in order."""
    controls = ElevenControls()
    for note in notes:
        controls.apply(note)
    return controls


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
def retry_delay(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retrying: Retry-After (seconds or HTTP date), else backoff. Capped."""
    backoff = float(2**attempt)
    header = resp.headers.get("retry-after")
    if not header:
        return backoff
    try:
        delay = float(header)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return backoff
    return min(max(delay, 0.0), MAX_RETRY_DELAY_SEC)


def post_with_retries(client: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.post(url, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # Only retried when the request never reached the server, so a take is never billed
            # twice. Other transport errors (e.g. a read timeout) fail the clip instead.
            if attempt == MAX_RETRIES:
                raise PipelineError(f"POST {url} failed after {attempt + 1} tries: {exc}") from exc
            time.sleep(2**attempt)
            continue
        except httpx.TransportError as exc:
            raise PipelineError(
                f"POST {url} failed ({type(exc).__name__}: {exc}); not retried because the "
                "request may already have been processed and billed"
            ) from exc
        if resp.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
            time.sleep(retry_delay(resp, attempt))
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
    source_file: str | None = None  # the clip's original video (tasks.json source_file), repo-relative
    note_style: str = "literal"  # "director": scene notes the model must interpret itself
    # Director clips, for backends with interprets_director_notes: every note so far, as the
    # plain notes the pipeline interpreted them as (None otherwise).
    interpreted_notes: list[str] | None = None


@dataclass
class RoundResult:
    audio: Audio | None  # None in dry-run
    api_params: dict[str, Any]
    prior_audio: dict[str, Any]  # how (or whether) the previous take was used
    state: dict[str, Any]
    response: dict[str, Any] = field(default_factory=dict)  # what the model reported back


class Backend:
    model_id: str
    env_key: str

    def __init__(self, client: httpx.Client | None):
        self.client = client

    @property
    def api_key(self) -> str:
        return os.environ[self.env_key]

    def credential_problem(self) -> str | None:
        """Why this backend can't authenticate, or None. Checked in preflight (not in dry runs)."""
        if not os.environ.get(self.env_key):
            return f"{self.model_id}: {self.env_key} is not set"
        return None

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (api_params, prior_audio_info) without calling the API."""
        raise NotImplementedError

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        """Call the API with api_params; return (audio, state for the next round)."""
        raise NotImplementedError

    def preflight(self, tasks: list[dict]) -> list[str]:
        """Problems that would make this backend fail; checked before any API call."""
        return []

    # True for models with no free-text input: on director clips they get the pipeline's
    # interpretation of each note (DIRECTOR_TRAIT_NOTES) instead of the scene note itself.
    interprets_director_notes = False

    def skip_reason(self, task: dict) -> str | None:
        """Why this model doesn't run this clip at all (None: it does)."""
        return None

    def notes_for(self, req: RoundRequest) -> list[str]:
        """Every note so far, as this model should act on them."""
        return req.interpreted_notes or (req.prior_instructions + [req.instruction])

    def run(self, req: RoundRequest, dry_run: bool) -> RoundResult:
        api_params, prior_audio = self.build(req)
        if dry_run:
            return RoundResult(None, api_params, prior_audio, req.state)
        self.last_response: dict[str, Any] = {}  # call() may fill this; it is logged
        audio, state = self.call(req, api_params)
        return RoundResult(audio, api_params, prior_audio, state, self.last_response)


class ElevenLabsV3(Backend):
    model_id = "eleven_v3"
    env_key = "ELEVENLABS_API_KEY"
    interprets_director_notes = True  # no free-text input; scene-note tags get read aloud
    url = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    # Premade voice, available on every account. Override with ELEVENLABS_VOICE_ID.
    default_voice_id = "JBFqnCBsd6RMkjVDRZzb"
    # WAV, not raw PCM: the docs don't state PCM bit depth or channels, a WAV header does.
    # 44.1 kHz needs the Pro tier, so stay at 24 kHz on Creator.
    output_format = "wav_24000"
    stability = 0.5  # API default

    def preflight(self, tasks: list[dict]) -> list[str]:
        problems = []
        for task in map(interpreted_task, tasks):
            controls = ElevenControls()
            for rnd in task["rounds"]:
                where = f"{self.model_id}: {task['clip_id']} round {rnd['round']}"
                note = round_note(rnd)
                for word in [v for _, kind, v in note_to_actions(note) if kind == "pause"]:
                    try:
                        insert_pauses(task.get("script") or "", [word])
                    except PipelineError as exc:
                        problems.append(f"{where}: {exc}")
                if not note_to_actions(note):
                    problems.append(
                        f"{where}: note maps to no audio tag, pace or pause: {note!r}. "
                        "Add a pattern to ELEVENLABS_TAG_LEXICON or ELEVENLABS_PACE_LEXICON."
                    )
                elif not controls.apply(note):
                    problems.append(
                        f"{where}: note only cancels something no earlier note asked for, so "
                        f"ElevenLabs would get no direction from it: {note!r}."
                    )
        return problems

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        notes = self.notes_for(req)
        c = notes_to_controls(notes)
        tags, dropped, pauses = c.tags, c.dropped, c.pauses
        text = " ".join([f"[{t}]" for t in tags] + [insert_pauses(req.line, pauses)])
        voice_settings: dict[str, Any] = {"stability": self.stability}
        if c.speed is not None:
            voice_settings["speed"] = c.speed
        voice_id = os.environ.get("ELEVENLABS_VOICE_ID", self.default_voice_id)
        api_params = {
            "endpoint": self.url.format(voice_id=voice_id),
            "query": {"output_format": self.output_format},
            "body": {
                "text": text,
                "model_id": self.model_id,
                "voice_settings": voice_settings,
            },
            "direction_channel": "inline audio tags + voice_settings.speed (cumulative over all notes)",
            "tags_dropped_by_later_notes": dropped,
            **({"director_notes_interpreted_as": notes} if req.interpreted_notes else {}),
            "pauses_after": pauses,
            "target_duration_sent": False,
        }
        prior_audio = {
            "path": req.prior_audio_path,
            "used": False,
            "how": f"{self.model_id} text-to-speech takes no reference audio; note history is sent as tags",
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



class ElevenLabsV4(ElevenLabsV3):
    """Eleven v4: same request shape and control channel as v3 (inline audio tags,
    voice_settings.speed, "..." pauses), so the two are directly comparable and the
    difference measured is the model. v4 drops SSML <break>, which the v3 path never sends."""
    model_id = "eleven_v4"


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


class GeminiTTSViaGateway(Backend):
    """Google Gemini TTS through Vercel AI Gateway's speech REST endpoint.

    Request shape from Vercel's text-to-speech docs (checked 2026-12-05): POST
    /v4/ai/speech-model with the model in an `ai-model-id` header and {text, voice,
    outputFormat, instructions} in the body; the response is {"audio": <base64>, "warnings": []}.
    The docs list `instructions` for Google models (pace goes there too: Gemini has no `speed`)
    but don't say the REST route forwards it. Unsupported options come back as warnings rather
    than errors, so ANY warning fails the clip: a stripped `instructions` would otherwise give
    Gemini an undirected take and an unfair comparison.
    """

    model_id = "gemini-tts"
    env_key = "AI_GATEWAY_API_KEY"
    url = "https://ai-gateway.vercel.sh/v4/ai/speech-model"
    default_model = "google/gemini-3.8-flash-tts"  # override with GEMINI_TTS_MODEL
    default_voice = "Kore"  # Google's default voice; override with GEMINI_TTS_VOICE
    protocol_headers = {
        "ai-gateway-protocol-version": "0.0.1",
        "ai-speech-model-specification-version": "4",
    }

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        api_params = {
            "endpoint": self.url,
            "headers": {
                **self.protocol_headers,
                "ai-model-id": os.environ.get("GEMINI_TTS_MODEL", self.default_model),
            },
            "body": {
                "text": req.line,
                "voice": os.environ.get("GEMINI_TTS_VOICE", self.default_voice),
                # Same direction text as OpenAI, so the two text-instructed models are comparable.
                "instructions": compose_direction(
                    req.prior_instructions, req.instruction, req.target_duration_sec
                ),
                "outputFormat": "wav",
            },
            "direction_channel": "instructions field via AI Gateway (full note history)",
            "target_duration_sent": bool(req.target_duration_sec),
        }
        prior_audio = {
            "path": req.prior_audio_path,
            "used": False,
            "how": "the gateway speech endpoint takes no reference audio; note history is sent in instructions",
        }
        return api_params, prior_audio

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        resp = post_with_retries(
            self.client,
            api_params["endpoint"],
            headers={"Authorization": f"Bearer {self.api_key}", **api_params["headers"]},
            json=api_params["body"],
        )
        data = resp.json()
        warnings = data.get("warnings") or []
        if warnings:
            raise PipelineError(
                "AI Gateway returned warnings, so part of the request may have been ignored "
                f"(e.g. instructions stripped); refusing to keep this take: {json.dumps(warnings)[:500]}"
            )
        if not data.get("audio"):
            raise PipelineError(f"AI Gateway returned no audio: {json.dumps(data)[:300]}")
        return audio_from_wav_bytes(base64.b64decode(data["audio"])), {}


# Step-Audio-EditX only accepts fixed labels (see its tts_infer.py --edit-info choices), so each
# ElevenLabs-lexicon control is mapped to the closest label. Best effort, and said so in the
# writeup: there is no pitch edit, so lower pitch uses the "deeply" style and higher pitch the
# "surprised" emotion; volume uses the "loudly" / "whisper" styles.
STEP_AUDIO_TAG_LABELS: dict[str, tuple[str, str]] = {
    "projecting loudly": ("style", "loudly"),
    "shouting": ("style", "shout"),
    "quietly": ("style", "whisper"),
    "whispers": ("style", "whisper"),
    "lower, deeper voice": ("style", "deeply"),
    "higher pitch": ("emotion", "surprised"),
    "surprised": ("emotion", "surprised"),
    "angry": ("emotion", "angry"),
    "sad": ("emotion", "sad"),
    "happy": ("emotion", "happy"),
    "excited": ("emotion", "excited"),
    "fearful": ("emotion", "fear"),
    "nervous": ("emotion", "fear"),
    "disgusted": ("emotion", "disgusted"),
    "tired": ("emotion", "depressed"),
    "calm": ("style", "gentle"),
    "warmly": ("style", "warm"),
    "hesitant": ("style", "shy"),
    "sarcastic": ("style", "arrogant"),
}
# Speed label for each (previous pace, new pace) change. A full swing (slower -> faster) is two
# steps, and going back to normal pace is one step the other way.
STEP_AUDIO_SPEED_LABELS: dict[tuple[float, float], str] = {
    (1.0, 0.85): "slower", (1.0, 1.15): "faster",
    (0.85, 1.0): "faster", (1.15, 1.0): "slower",
    (0.85, 1.15): "more faster", (1.15, 0.85): "more slower",
}


def step_audio_round_plan(script: str, prior: list[str], note: str) -> dict[str, Any]:
    """What one round asks Step-Audio-EditX to do, given the notes before it.

    Unlike the TTS models, Step-Audio-EditX edits the previous take, so a round applies only
    what the newest note ADDS. "Keep the lower pitch" needs no edit: the previous take already
    has it, and whether it survives the new edit is exactly what retention measures.
    A new pause re-voices the line with "..." after the word ("clone" in the same voice), then
    the new style/emotion/speed edits are applied on top.
    """
    before, after = notes_to_controls(prior), notes_to_controls(prior + [note])
    ops: list[dict[str, Any]] = []
    unexpressed: list[str] = []
    if [w.lower() for w in after.pauses] != [w.lower() for w in before.pauses]:
        ops.append({"edit_type": "clone", "target_text": insert_pauses(script, after.pauses)})
    # A label an earlier round already applied is in the previous take; don't apply it twice
    # (e.g. "quietly" then "whispers" both map to the whisper style).
    seen = {STEP_AUDIO_TAG_LABELS[t] for t in before.tags if t in STEP_AUDIO_TAG_LABELS}
    for tag in after.tags:
        if tag in before.tags:
            continue
        label = STEP_AUDIO_TAG_LABELS.get(tag)
        if label is None:
            unexpressed.append(f"tag [{tag}] has no Step-Audio-EditX label")
        elif label not in seen:
            seen.add(label)
            ops.append({"edit_type": label[0], "edit_info": label[1]})
    if after.speed != before.speed:
        pace = (before.speed or 1.0, after.speed or 1.0)  # None = normal pace
        speed_label = STEP_AUDIO_SPEED_LABELS.get(pace)
        if speed_label:
            ops.append({"edit_type": "speed", "edit_info": speed_label})
        else:
            unexpressed.append(f"pace {pace[0]} -> {pace[1]} has no Step-Audio-EditX label")
    unexpressed += [f"removed [{t}]" for t in before.tags if t not in after.tags]
    return {
        "prompt_text": insert_pauses(script, before.pauses),  # transcript of the input take
        "ops": ops,
        "unexpressed": unexpressed,
    }


class StepAudioEditXOnModal(Backend):
    """Step-Audio-EditX on Modal (generation/modal_step_audio.py). Edits the previous take.

    Round 1 edits the actor's original audio, extracted from the clip's source video; each
    later round edits the round before. Requires `pip install modal`, `modal setup`, and the
    app deployed with `python3 -m modal deploy generation/modal_step_audio.py`.
    """

    model_id = "step-audio-editx"
    interprets_director_notes = True  # fixed edit labels only
    env_key = ""  # Modal authenticates with its own token (~/.modal.toml), not an env var

    def credential_problem(self) -> str | None:
        from step_audio_config import APP_NAME, CLASS_NAME

        return modal_deploy_problem(self.model_id, APP_NAME, CLASS_NAME, "modal_step_audio.py")

    def preflight(self, tasks: list[dict]) -> list[str]:
        problems = ElevenLabsV3(None).preflight(tasks)  # same note lexicons
        problems = [p.replace("eleven_v3:", f"{self.model_id}:", 1) for p in problems]
        for task in map(interpreted_task, tasks):
            src = task.get("source_file")
            if not src or not (REPO_ROOT / src).exists():
                problems.append(f"{self.model_id}: {task['clip_id']}: source video not found: {src!r}")
            prior: list[str] = []
            for rnd in task["rounds"]:
                try:
                    plan = step_audio_round_plan(task.get("script") or "", prior, round_note(rnd))
                except PipelineError:
                    break  # already reported by the lexicon preflight
                # A round with no ops is fine ("keep the pitch": the take passes through unedited).
                # One whose new traits all have no label fails only that clip, in call().
                prior.append(round_note(rnd))
        return problems

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        from step_audio_config import APP_NAME, CLASS_NAME, GPU, REPO_COMMIT  # no `modal` needed

        notes = self.notes_for(req)
        plan = step_audio_round_plan(req.line, notes[:-1], notes[-1])
        first = req.round_num == 1
        api_params = {
            "endpoint": f"modal://{APP_NAME}/{CLASS_NAME}.run",
            "repo_commit": REPO_COMMIT,
            "gpu": GPU,
            "input": f"audio of {req.source_file}" if first else "previous round's take",
            "prompt_text": plan["prompt_text"],
            "ops": plan["ops"],
            "unexpressed": plan["unexpressed"],
            **({"director_notes_interpreted_as": notes} if req.interpreted_notes else {}),
            "direction_channel": "edit labels for the newest note only, applied to the previous take",
            "target_duration_sent": False,
        }
        prior_audio = {
            "path": req.prior_audio_path,
            "used": not first,
            "how": (
                f"round 1 edits the actor's original audio from {req.source_file}"
                if first else "this round edits the previous take"
            ),
        }
        return api_params, prior_audio

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        import modal

        from step_audio_config import APP_NAME, CLASS_NAME

        if not api_params["ops"] and api_params["unexpressed"]:
            raise PipelineError(
                f"round {req.round_num}: nothing in the note can be expressed as a Step-Audio-EditX "
                f"edit ({'; '.join(api_params['unexpressed'])}): {req.instruction!r}"
            )
        if req.round_num == 1:
            source, kind = (REPO_ROOT / req.source_file).read_bytes(), "video"
        else:
            source, kind = Path(req.prior_audio_path).read_bytes(), "wav"
        cls = modal.Cls.from_name(APP_NAME, CLASS_NAME)
        try:
            result = modal_call(cls().run, source, kind, api_params["prompt_text"], api_params["ops"])
        except modal.exception.NotFoundError as exc:
            raise PipelineError(
                f"Modal app '{APP_NAME}' is not deployed: "
                "python3 -m modal deploy generation/modal_step_audio.py"
            ) from exc
        return audio_from_wav_bytes(result["wav"]), {}


# Longest a Modal call may take: a cold start that downloads weights fits well inside it.
# Without a limit, an app whose container crash-loops on startup makes .remote() wait forever.
MODAL_CALL_TIMEOUT_SEC = 1200


def modal_call(method: Any, *args: Any) -> Any:
    """method.remote(*args), but failing the clip after MODAL_CALL_TIMEOUT_SEC."""
    import modal

    call = method.spawn(*args)
    try:
        return call.get(timeout=MODAL_CALL_TIMEOUT_SEC)
    except (TimeoutError, modal.exception.TimeoutError) as exc:
        call.cancel()
        raise PipelineError(
            f"Modal call took over {MODAL_CALL_TIMEOUT_SEC}s; if its container is crash-looping, "
            "see `python3 -m modal app logs <app>`"
        ) from exc


def modal_deploy_problem(model_id: str, app_name: str, class_name: str, script: str) -> str | None:
    """Why a Modal-hosted backend can't run (not installed, not logged in, not deployed)."""
    try:
        import modal
    except ImportError:
        return f"{model_id}: the `modal` package is not installed (pip3 install modal)"
    # Looks the deployed class up on Modal: catches a missing login or an undeployed app
    # before any other model's paid calls, instead of failing every clip later.
    try:
        modal.Cls.from_name(app_name, class_name).hydrate()
    except modal.exception.NotFoundError:
        return (f"{model_id}: Modal app '{app_name}' is not deployed "
                f"(python3 -m modal deploy generation/{script})")
    except modal.exception.AuthError:
        return f"{model_id}: not logged in to Modal (python3 -m modal setup)"
    except Exception as exc:  # network etc.
        return f"{model_id}: could not reach Modal: {type(exc).__name__}: {exc}"
    return None


class IndexTTS2OnModal(Backend):
    """IndexTTS2 on Modal (generation/modal_indextts2.py): zero-shot TTS in the actor's voice.

    Every round speaks the clip's line in the voice of the actor's original audio (extracted
    from the clip's source video) and sends all notes so far as `emo_text`, the model's only
    free-text channel. A bundled Qwen model turns that text into 8 emotion scores, which are
    logged under `response`. Pitch, volume, pause and duration notes have no channel, so they
    only count if the emotion model happens to pick them up; the writeup should say so.
    """

    model_id = "indextts2"
    env_key = ""  # Modal authenticates with its own token (~/.modal.toml), not an env var

    def credential_problem(self) -> str | None:
        from indextts2_config import APP_NAME, CLASS_NAME

        return modal_deploy_problem(self.model_id, APP_NAME, CLASS_NAME, "modal_indextts2.py")

    def preflight(self, tasks: list[dict]) -> list[str]:
        problems = []
        for task in tasks:
            src = task.get("source_file")
            if not src or not (REPO_ROOT / src).exists():
                problems.append(f"{self.model_id}: {task['clip_id']}: source video not found: {src!r}")
        return problems

    def build(self, req: RoundRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        from indextts2_config import (
            APP_NAME, CLASS_NAME, EMO_ALPHA, GPU, REPO_COMMIT, SEED, WEIGHTS_REPO, WEIGHTS_REVISION,
        )

        api_params = {
            "endpoint": f"modal://{APP_NAME}/{CLASS_NAME}.run",
            "repo_commit": REPO_COMMIT,
            "weights": f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}",
            "gpu": GPU,
            "text": req.line,
            "voice_reference": f"audio of {req.source_file}",
            # Just the notes: emo_text goes to an emotion classifier, so the ADR framing and
            # target duration that compose_direction adds for the instruction-following models
            # would only dilute it.
            "emo_text": " ".join(req.prior_instructions + [req.instruction]),
            "emo_alpha": EMO_ALPHA,
            "seed": SEED,
            "direction_channel": "emo_text -> 8 emotion scores (full note history)",
            "target_duration_sent": False,
        }
        prior_audio = {
            "path": req.prior_audio_path,
            "used": False,
            "how": (
                "not sent: every round is voiced from the actor's original audio, "
                "with the note history in emo_text"
            ),
        }
        return api_params, prior_audio

    def call(self, req: RoundRequest, api_params: dict[str, Any]) -> tuple[Audio, dict[str, Any]]:
        import modal

        from indextts2_config import APP_NAME, CLASS_NAME

        source = (REPO_ROOT / req.source_file).read_bytes()
        cls = modal.Cls.from_name(APP_NAME, CLASS_NAME)
        try:
            result = modal_call(cls().run, source, "video", api_params["text"], api_params["emo_text"])
        except modal.exception.NotFoundError as exc:
            raise PipelineError(
                f"Modal app '{APP_NAME}' is not deployed: "
                "python3 -m modal deploy generation/modal_indextts2.py"
            ) from exc
        self.last_response = {"emotion_vector": result["emotion_vector"]}
        return audio_from_wav_bytes(result["wav"]), {}


BACKENDS: dict[str, type[Backend]] = {
    b.model_id: b for b in (
        ElevenLabsV3, ElevenLabsV4, OpenAIMiniTTS, GeminiTTSViaGateway, StepAudioEditXOnModal,
        IndexTTS2OnModal,
    )
}
# Hume Octave was in Tier 1 but was dropped: no credits.
TIER1 = ["eleven_v3", "gpt-4o-mini-tts"]
TIER2 = ["eleven_v4", "gemini-tts"]  # spec: add once Tier 1 runs clean; run with --models ...
TIER3 = ["step-audio-editx", "indextts2"]  # open-source models, on Modal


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
    source_file: str | None = None,
    note_style: str = "literal",
    interpreted_notes: list[str] | None = None,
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
        source_file=source_file,
        note_style=note_style,
        interpreted_notes=interpreted_notes,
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
        "output": rel(wav_path),
        "duration_sec": round(result.audio.duration_sec, 3) if result.audio else None,
        "target_duration_sec": target_duration_sec,
        **({"response": result.response} if result.response else {}),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return str(wav_path), entry, result.state


def backend_interpreted_notes(backend: Backend, task: dict, round_num: int) -> list[str] | None:
    """Interpreted notes up to round_num, if this backend gets them for this task."""
    if not backend.interprets_director_notes or note_style(task) != "director":
        return None
    return [interpreted_note(r) for r in task["rounds"] if r["round"] <= round_num]


def planned_api_params(backend: Backend, task: dict, line: str) -> list[dict[str, Any]]:
    """The api_params each round would send right now, JSON-normalised for comparison."""
    params, prior = [], []
    for rnd in task["rounds"]:
        req = RoundRequest(
            clip_id=task["clip_id"], round_num=rnd["round"], line=line, instruction=round_note(rnd),
            prior_instructions=list(prior), prior_audio_path=None,
            target_duration_sec=task.get("original_duration_sec"),
            source_file=task.get("source_file"), note_style=note_style(task),
            interpreted_notes=backend_interpreted_notes(backend, task, rnd["round"]),
        )
        params.append(json.loads(json.dumps(backend.build(req)[0])))
        prior.append(round_note(rnd))
    return params


def existing_clip_status(backend: Backend, clip_dir: Path, task: dict, line: str) -> str:
    """'missing', 'complete', or why the existing takes no longer match what would be sent.

    A clip counts as complete only if its log shows the same notes, line and target duration
    as tasks.json AND the exact requests that would be sent now. So replacing notes under the
    same clip_id, changing a voice (ELEVENLABS_VOICE_ID / OPENAI_TTS_VOICE), editing the note
    mapping or any request setting all regenerate the clip instead of mixing old and new takes.
    """
    log_path = clip_dir / "generation_log.json"
    if not log_path.exists():
        return "missing"
    try:
        log = json.loads(log_path.read_text())
        logged = [(e["round"], e["instruction"], e["line"], e.get("target_duration_sec")) for e in log]
        logged_params = [e["api_params"] for e in log]
    except (ValueError, KeyError, TypeError):
        return "unreadable log"
    wanted = [
        (r["round"], round_note(r), line, task.get("original_duration_sec")) for r in task["rounds"]
    ]
    if logged != wanted:
        return "notes, line or target duration changed since these takes were made"
    if logged_params != planned_api_params(backend, task, line):
        return "request settings changed (voice, note mapping or model parameters)"
    if not all((clip_dir / f"round_{r['round']}.wav").exists() for r in task["rounds"]):
        return "a round's wav is missing"
    return "complete"


def staging_dir(output_dir: Path, model_id: str, clip_id: str) -> Path:
    # Hidden, and outside the <model_id>/<clip_id> tree the grader reads.
    return output_dir / ".staging" / model_id / clip_id


def backup_dir(output_dir: Path, model_id: str, clip_id: str) -> Path:
    return output_dir / ".staging" / model_id / f"{clip_id}.previous"


def recover_interrupted_publish(output_dir: Path, model_id: str, clip_id: str) -> None:
    """Undo a publish that was interrupted between its two renames (see publish_clip)."""
    clip_dir = output_dir / model_id / clip_id
    backup = backup_dir(output_dir, model_id, clip_id)
    if backup.exists():
        if clip_dir.exists():
            shutil.rmtree(backup)  # the swap finished; only the cleanup was cut off
        else:
            backup.rename(clip_dir)  # the old set was moved aside but the new one never arrived


def publish_clip(staged: Path, clip_dir: Path, backup: Path) -> None:
    """Swap a fully generated clip into place as a whole folder.

    Two directory renames, each atomic: the old set moves aside, then the new set moves in.
    An interruption leaves either the old set, the new set, or no clip folder plus a backup
    that recover_interrupted_publish restores. Never a mix of old and new takes.
    """
    clip_dir.parent.mkdir(parents=True, exist_ok=True)
    if backup.exists():
        shutil.rmtree(backup)
    if clip_dir.exists():
        clip_dir.rename(backup)
    staged.rename(clip_dir)
    if backup.exists():
        shutil.rmtree(backup)


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def run_clip(backend: Backend, task: dict, line: str, output_dir: Path, *, dry_run: bool) -> None:
    """Generate every round of one clip.

    Takes are built in a staging folder and only replace the clip's existing takes once all
    rounds succeed, so a failure (or a --force rerun that fails) never destroys a complete set.
    A failed attempt's partial takes and log stay in staging for debugging until the next run.
    """
    clip_id = task["clip_id"]
    clip_dir = output_dir / backend.model_id / clip_id
    work_dir = staging_dir(output_dir, backend.model_id, clip_id)
    if not dry_run and work_dir.exists():
        shutil.rmtree(work_dir)  # leftovers from an earlier failed attempt
    log: list[dict] = []
    prior_instructions: list[str] = []
    prior_audio_path: str | None = None
    state: dict[str, Any] = {}
    for rnd in task["rounds"]:
        wav_path, entry, state = generate_round(
            backend,
            clip_id,
            rnd["round"],
            round_note(rnd),
            prior_instructions,
            prior_audio_path,
            line=line,
            target_duration_sec=task.get("original_duration_sec"),
            source_file=task.get("source_file"),
            note_style=note_style(task),
            interpreted_notes=backend_interpreted_notes(backend, task, rnd["round"]),
            clip_dir=work_dir,
            state=state,
            dry_run=dry_run,
        )
        # Log final locations, not the staging folder the takes are built in.
        entry["output"] = rel(clip_dir / f"round_{rnd['round']}.wav")
        if prior_audio_path:
            entry["prior_audio"]["path"] = rel(clip_dir / Path(prior_audio_path).name)
        log.append(entry)
        if dry_run:
            print(json.dumps(entry, indent=2))
        else:
            # Rewrite the log after every round so a failure mid-clip still leaves a record.
            (work_dir / "generation_log.json").write_text(json.dumps(log, indent=2) + "\n")
            print(
                f"  {backend.model_id}/{clip_id} round {rnd['round']}: "
                f"{entry['duration_sec']:.2f}s (target {entry['target_duration_sec']}s)"
            )
        prior_instructions.append(round_note(rnd))
        prior_audio_path = wav_path
    if not dry_run:
        publish_clip(work_dir, clip_dir, backup_dir(output_dir, backend.model_id, clip_id))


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
    problems: list[str] = []
    lines: dict[str, str] = {}
    for task in tasks:
        try:
            lines[task["clip_id"]] = task_script(task)
        except PipelineError as exc:
            problems.append(str(exc))
        if len(task["rounds"]) != 3:
            print(f"warning: {task['clip_id']} has {len(task['rounds'])} rounds, spec expects 3", file=sys.stderr)
    backends = [BACKENDS[m](None) for m in model_ids]
    for backend in backends:
        problems += backend.preflight([t for t in tasks if not backend.skip_reason(t)])
        if not dry_run and (problem := backend.credential_problem()):
            problems.append(problem)
    if problems:
        raise PipelineError("Preflight failed:\n  - " + "\n  - ".join(problems))
    client = None if dry_run else httpx.Client(timeout=HTTP_TIMEOUT)
    for backend in backends:
        backend.client = client

    failures: list[str] = []
    try:
        for backend in backends:
            print(f"== {backend.model_id}")
            for task in tasks:
                clip_dir = output_dir / backend.model_id / task["clip_id"]
                if reason := backend.skip_reason(task):
                    print(f"  {backend.model_id}/{task['clip_id']}: not run ({reason})")
                    continue
                try:
                    if not dry_run:
                        recover_interrupted_publish(output_dir, backend.model_id, task["clip_id"])
                    if not dry_run and not force:
                        status = existing_clip_status(backend, clip_dir, task, lines[task["clip_id"]])
                        if status == "complete":
                            print(f"  {backend.model_id}/{task['clip_id']}: complete, skipping (use --force to redo)")
                            continue
                        if status != "missing":
                            print(f"  {backend.model_id}/{task['clip_id']}: regenerating ({status})")
                    run_clip(backend, task, lines[task["clip_id"]], output_dir, dry_run=dry_run)
                except Exception as exc:  # noqa: BLE001 - one clip failing must not stop the others
                    # Report loudly at the end; the error type is kept so real bugs stay visible.
                    msg = str(exc) if isinstance(exc, PipelineError) else f"{type(exc).__name__}: {exc}"
                    failures.append(f"{backend.model_id}/{task['clip_id']}: {msg}")
                    print(f"  FAILED {backend.model_id}/{task['clip_id']}: {msg}", file=sys.stderr)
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
    parser.add_argument(
        "--models", nargs="+", default=TIER1,
        help=f"model_ids to run (default: {' '.join(TIER1)}; also available: {' '.join(TIER2 + TIER3)})",
    )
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
