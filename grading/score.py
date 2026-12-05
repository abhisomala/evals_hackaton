#!/usr/bin/env python3
"""Locked-Take Direction grader: Retention + Lock per model_id x clip_id x round.

Usage: python grading/score.py [--tasks ...] [--outputs-dir ...] [--clips-dir ...]
                               [--results ...] [--models m1 m2 ...]
"""

import argparse
import csv
import json
import logging
import math
import os
import pickle
import shutil
import re
import subprocess
import sys
import tempfile
from functools import lru_cache

import jiwer
import librosa
import numpy as np

logger = logging.getLogger("grading")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 16000

SYNCNET_DIR = os.path.abspath(os.environ.get("SYNCNET_DIR", os.path.join(REPO_ROOT, "syncnet_python")))
SYNCNET_PYTHON = os.path.abspath(os.path.expanduser(
    os.environ.get("SYNCNET_PYTHON", "~/miniforge3/envs/syncnet/bin/python")
))
# run_pipeline.py defaults to --min_track 100 (4 s @ 25 fps), longer than our 2-5 s clips.
SYNCNET_MIN_TRACK = int(os.environ.get("SYNCNET_MIN_TRACK", "25"))
SYNCNET_TIMEOUT_SEC = int(os.environ.get("SYNCNET_TIMEOUT_SEC", "1800"))
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_SAVEDIR = os.environ.get(
    "ECAPA_SAVEDIR", os.path.expanduser("~/.cache/evals_hackaton/spkrec-ecapa-voxceleb")
)

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")

DEFAULT_CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
RESULT_COLUMNS = [
    "model_id", "clip_id", "base_clip_id", "path", "round", "retention_score",
    "lipsync_lse_d", "lipsync_lse_c", "duration_match", "same_words", "duration_fit",
    "directability_score", "notes",
]

# directability_score = mean(retention_score, lock_norm), where
# lock_norm = clip((lipsync_lse_c - FLOOR) / (CEIL - FLOOR), 0, 1) * max(0, 1 - |av_offset| / 15).
# The offset factor stops SyncNet's best-shift search from giving full lock credit to audio that
# only syncs after shifting it up to 15 frames (0.6 s) against the picture.
# FLOOR / CEIL are the mean LSE-C of digital silence / of each clip's own soundtrack on the
# 20 real clips (grading/reference/summary.csv), so 0 = "no better than silence" and
# 1 = "as locked as the original recording".
LOCK_LSE_C_FLOOR = 0.8191
LOCK_LSE_C_CEIL = 5.0359
LOCK_OFFSET_ZERO_FRAMES = 15


def lock_norm(lse_c, av_offset_frames=0):
    conf = np.clip((lse_c - LOCK_LSE_C_FLOOR) / (LOCK_LSE_C_CEIL - LOCK_LSE_C_FLOOR), 0, 1)
    return float(conf * max(0.0, 1 - abs(av_offset_frames) / LOCK_OFFSET_ZERO_FRAMES))


def directability(retention_score, lse_c, av_offset_frames=0):
    return (retention_score + lock_norm(lse_c, av_offset_frames)) / 2.0

# Trait tag -> list of (acoustic feature, expected direction). +1 = increases, -1 = decreases.
TRAIT_FEATURES = {
    "anger": [("rms_mean", +1), ("f0_mean", +1), ("f0_std", +1)],
    "quiet": [("rms_mean", -1)],
    "lower_energy": [("rms_mean", -1), ("f0_std", -1)],
    "slower_pace": [("speaking_rate", -1)],
    "faster_pace": [("speaking_rate", +1)],
    "hesitant": [("pause_ratio", +1), ("speaking_rate", -1)],
    "warmth": [("spectral_centroid", -1)],
    "louder": [("rms_mean", +1)],
    "quieter": [("rms_mean", -1)],
    "higher_pitch": [("f0_mean", +1)],
    "lower_pitch": [("f0_mean", -1)],
}

# Absolute (not round-over-round) checks.
SAME_WORDS_TRAIT = "same_words"              # Whisper transcript vs task script, scored 1 - WER
FITS_DURATION_TRAIT = "fits_original_duration"
# A take fits if duration_match <= max(0.5 s, 15% of the original clip). See README: grounded
# in how far human re-readings of the same line land from the clip in the reference run.
FITS_DURATION_MIN_TOL_SEC = 0.5
FITS_DURATION_TOL_FRACTION = 0.15


def fits_duration_tolerance(original_duration_sec):
    return max(FITS_DURATION_MIN_TOL_SEC, FITS_DURATION_TOL_FRACTION * float(original_duration_sec))
# Word-level pause placement needs word timestamps; intentionally out of scope for now.
PAUSE_TRAIT = re.compile(r"pause_after_(\w+)")
# pause_after_<word>: the longest silence between the start of <word> and the end of the next
# word must exceed the clip's baseline (round 1 when it has no pause note, else 0) by this much.
# Absolute seconds, not the 5% NEW_TRAIT_MIN_CHANGE: the baseline is ~0 s, so a relative change
# is undefined. Unpaused readings measure <= 0.05 s (README), so 0.15 s is 3x the noise floor.
PAUSE_MIN_INCREASE_SEC = 0.15
PAUSE_SILENCE_DB = 30.0       # a frame is silent if its RMS is 30 dB below the take's 95th pct
PAUSE_HOP = 160               # 10 ms at 16 kHz
PAUSE_FRAME = 400             # 25 ms

# Change thresholds vs the previous round (relative; absolute for ABSOLUTE_CHANGE_FEATURES).
NEW_TRAIT_MIN_CHANGE = 0.05   # new trait must move its feature >= 5% in the expected direction
RETAIN_MAX_REGRESSION = 0.10  # retained trait fails if its feature moves >10% the wrong way


class GradingError(RuntimeError):
    pass


# ---------------------------------------------------------------- features

def _load(wav_path):
    if not os.path.isfile(wav_path):
        raise GradingError(f"missing wav: {wav_path}")
    y, _ = librosa.load(wav_path, sr=SR, mono=True)
    return y


@lru_cache(maxsize=None)
def acoustic_features(wav_path):
    """librosa features. Values are NaN when the audio has no voiced/non-silent content."""
    y = _load(wav_path)
    duration = len(y) / SR
    feats = {"duration": duration}

    rms = librosa.feature.rms(y=y)[0]
    voiced_intervals = librosa.effects.split(y, top_db=35) if np.any(y) else np.empty((0, 2))
    active_sec = float(sum(e - s for s, e in voiced_intervals)) / SR
    has_audio = active_sec > 0.05

    feats["rms_mean"] = float(np.mean(rms)) if has_audio else math.nan
    feats["pause_ratio"] = (1.0 - active_sec / duration) if (has_audio and duration > 0) else math.nan

    if has_audio:
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=SR
        )
        f0v = f0[voiced_flag & ~np.isnan(f0)]
    else:
        f0v = np.array([])
    feats["f0_mean"] = float(np.mean(f0v)) if f0v.size else math.nan
    feats["f0_std"] = float(np.std(f0v)) if f0v.size else math.nan

    if has_audio:
        onsets = librosa.onset.onset_detect(y=y, sr=SR, units="time")
        feats["speaking_rate"] = len(onsets) / active_sec  # onsets per second of speech
        centroid = librosa.feature.spectral_centroid(y=y, sr=SR)[0]
        loud = rms[: len(centroid)] > 1e-4
        feats["spectral_centroid"] = float(np.mean(centroid[loud])) if np.any(loud) else math.nan
    else:
        feats["speaking_rate"] = math.nan
        feats["spectral_centroid"] = math.nan
    return feats


@lru_cache(maxsize=1)
def _ecapa():
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(
        source=ECAPA_SOURCE, savedir=ECAPA_SAVEDIR, run_opts={"device": "cpu"}
    )


@lru_cache(maxsize=None)
def ecapa_embedding(wav_path):
    import torch
    y = _load(wav_path)
    if not np.any(y):
        return None  # cosine similarity is undefined for digital silence
    with torch.no_grad():
        emb = _ecapa().encode_batch(torch.from_numpy(y).float().unsqueeze(0))
    return emb.squeeze().cpu().numpy()


def _cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Bounded 0-1 features whose baseline is often exactly 0: compare absolute change instead.
ABSOLUTE_CHANGE_FEATURES = {"pause_ratio"}


def _change(feat, cur, prev):
    if math.isnan(cur) or math.isnan(prev):
        return math.nan
    if feat in ABSOLUTE_CHANGE_FEATURES:
        return cur - prev
    if prev == 0:
        return math.nan
    return (cur - prev) / abs(prev)


@lru_cache(maxsize=1)
def _whisper():
    import whisper
    return whisper.load_model(WHISPER_MODEL, device="cpu")


@lru_cache(maxsize=None)
def _transcription(wav_path):
    """(text, [(word, start_sec, end_sec), ...]) from one Whisper pass with word timestamps.
    Digital silence / no speech -> ("", []) (Whisper hallucinates on it)."""
    if math.isnan(acoustic_features(wav_path)["rms_mean"]):
        return "", ()
    out = _whisper().transcribe(wav_path, language="en", fp16=False, temperature=0.0,
                                condition_on_previous_text=False, word_timestamps=True)
    words = tuple((w["word"], float(w["start"]), float(w["end"]))
                  for seg in out["segments"] for w in seg.get("words", []))
    return out["text"].strip(), words


def transcribe(wav_path):
    return _transcription(wav_path)[0]


def _bare(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def pause_after(wav_path, word):
    """Seconds of the longest silence between the start of `word` and the end of the word
    after it. Whisper's word timestamps locate the two words but are contiguous (a pause is
    absorbed into a neighbouring word), so the silence itself is measured on the frame RMS.
    NaN if the take is silent, `word` was not heard, or it is the last word."""
    words = _transcription(wav_path)[1]
    idx = next((i for i, w in enumerate(words) if _bare(w[0]) == _bare(word)), None)
    if idx is None or idx + 1 >= len(words):
        return math.nan
    rms = librosa.feature.rms(y=_load(wav_path), frame_length=PAUSE_FRAME, hop_length=PAUSE_HOP)[0]
    silent = rms < np.percentile(rms, 95) * 10 ** (-PAUSE_SILENCE_DB / 20)
    lo = int(words[idx][1] * SR / PAUSE_HOP)
    hi = int(words[idx + 1][2] * SR / PAUSE_HOP)
    best = run = 0
    for is_silent in silent[lo:hi]:
        run = run + 1 if is_silent else 0
        best = max(best, run)
    return best * PAUSE_HOP / SR


_WER_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(), jiwer.ReduceToListOfListOfWords(),
])


# Contractions are expanded on BOTH sides, so "I am" for "I'm" is not a word error.
# 's is only expanded after these words (elsewhere it is a possessive: "doctor's"); 's -> is and
# 'd -> would are picked as the canonical forms.
_IRREGULAR_NT = {"won't": "will not", "can't": "can not", "shan't": "shall not",
                 "cannot": "can not", "ain't": "is not"}
_S_IS_WORDS = ("it", "he", "she", "that", "there", "here", "what", "who", "where", "how", "when")
_CONTRACTION_SUBS = [
    (re.compile(r"\b(" + "|".join(map(re.escape, _IRREGULAR_NT)) + r")\b"),
     lambda m: _IRREGULAR_NT[m.group(1)]),
    (re.compile(r"\b(\w+)n't\b"), r"\1 not"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\blet's\b"), "let us"),
    (re.compile(r"\b(" + "|".join(_S_IS_WORDS) + r")'s\b"), r"\1 is"),
    (re.compile(r"\b(\w+)'re\b"), r"\1 are"),
    (re.compile(r"\b(\w+)'ll\b"), r"\1 will"),
    (re.compile(r"\b(\w+)'ve\b"), r"\1 have"),
    (re.compile(r"\b(\w+)'d\b"), r"\1 would"),
]


def expand_contractions(text):
    text = re.sub("[\u2018\u2019\u02bc`]", "'", text.lower())
    for pattern, repl in _CONTRACTION_SUBS:
        text = pattern.sub(repl, text)
    return text


def word_error_rate(reference, hypothesis):
    reference, hypothesis = expand_contractions(reference), expand_contractions(hypothesis)
    if not _WER_TRANSFORM(hypothesis)[0]:
        return 1.0
    return float(jiwer.wer(reference, hypothesis, reference_transform=_WER_TRANSFORM,
                           hypothesis_transform=_WER_TRANSFORM))


# ---------------------------------------------------------------- retention

def score_retention(wav_path, round_num, expected_retained, expected_new, original_wav,
                    script=None, duration_match=None, original_duration_sec=None):
    """Returns a dict of sub-scores; `retention_score` is the collapsed 0-1 summary value.

    Every round (1-3) of both paths is compared against the clip's ORIGINAL, pre-instruction
    audio (`original_wav`, extracted from the source video), not against the previous take:
      - retained_acoustic: fraction of retained-trait feature checks that did NOT regress
        by more than RETAIN_MAX_REGRESSION. Features that this round's new traits are
        allowed to move are exempt (e.g. "quiet" legitimately lowers the RMS that "anger" raised).
      - new_trait: fraction of new-trait feature checks that moved >= NEW_TRAIT_MIN_CHANGE
        in the expected direction.
      - embedding_similarity: ECAPA cosine similarity to the original audio, clipped to [0,1].
      - same_words (if tagged): max(0, 1 - WER) of the Whisper transcript vs `script`,
        contractions expanded on both sides.
      - duration_fit (if fits_original_duration is tagged): 1 if Lock's duration_match
        <= fits_duration_tolerance(original_duration_sec) else 0.
      - pause_after_<word>: pause_after() must exceed the baseline by PAUSE_MIN_INCREASE_SEC.
        Baseline = pause_after(original_wav) (0 if the word is not found there). Counts as a new_trait check when the tag is new this round and as a
        retained_acoustic check when it is retained.
      retention_score = mean of the available sub-scores. A silent take scores 0 on the
      acoustic and ECAPA sub-scores (they cannot be dropped as NaN, or silence would outrank speech).
    Raises GradingError if a round ends up with no computable sub-score (all NaN).
    """
    feats = acoustic_features(wav_path)
    result = {
        "retention_score": math.nan,
        "retained_acoustic": math.nan,
        "new_trait": math.nan,
        "embedding_similarity": math.nan,
        "same_words": math.nan,
        "duration_fit": math.nan,
        "features": feats,
        "notes": [],
    }

    all_traits = list(expected_retained) + list(expected_new)
    pause_pass = {}  # trait -> True / False, only for pauses that could be measured
    for trait in sorted({t for t in all_traits if PAUSE_TRAIT.fullmatch(t)}):
        word = PAUSE_TRAIT.fullmatch(trait).group(1)
        cur = pause_after(wav_path, word)
        if math.isnan(cur):
            # No pause can follow a word that was not spoken: fail it rather than drop it,
            # or omitting the word would outrank saying it without the pause.
            pause_pass[trait] = False
            result["notes"].append(f"{trait}: fail ('{word}' not heard or is the last word)")
            continue
        base = pause_after(original_wav, word)
        base_txt = "original baseline 0 (word not found)" if math.isnan(base) else f"original baseline {base:.2f}s"
        base = 0.0 if math.isnan(base) else base
        pause_pass[trait] = (cur - base) >= PAUSE_MIN_INCREASE_SEC
        result["notes"].append(
            f"{trait}: {cur:.2f}s silence, {base_txt}, "
            f"{'pass' if pause_pass[trait] else 'fail'} (needs +{PAUSE_MIN_INCREASE_SEC}s)")
    if SAME_WORDS_TRAIT in all_traits:
        if not script:
            raise GradingError(f"same_words is tagged but the task has no script: {wav_path}")
        transcript = transcribe(wav_path)
        wer = word_error_rate(script, transcript)
        result["same_words"] = max(0.0, 1.0 - wer)
        result["transcript"] = transcript
        clean = re.sub(r"[;\n\r\"]", " ", transcript)
        result["notes"].append(f'same_words: wer={wer:.3f} heard="{clean}"')
    if FITS_DURATION_TRAIT in all_traits:
        if duration_match is None or math.isnan(duration_match):
            raise GradingError(f"fits_original_duration is tagged but no duration_match: {wav_path}")
        if not original_duration_sec:
            raise GradingError(
                f"fits_original_duration is tagged but no original_duration_sec: {wav_path}")
        tol = fits_duration_tolerance(original_duration_sec)
        fits = duration_match <= tol
        result["duration_fit"] = 1.0 if fits else 0.0
        result["notes"].append(
            f"fits_original_duration: {'yes' if fits else 'no'} "
            f"(off by {duration_match:.2f}s, tolerance {tol:.2f}s)")

    special = {SAME_WORDS_TRAIT, FITS_DURATION_TRAIT}
    unmapped = sorted({t for t in all_traits if t not in TRAIT_FEATURES and t not in special
                       and not PAUSE_TRAIT.fullmatch(t)})
    if unmapped:
        result["notes"].append("unmapped traits: " + "|".join(unmapped))
        logger.warning("%s: traits with no acoustic mapping: %s", wav_path, unmapped)

    if not original_wav or not os.path.isfile(original_wav):
        raise GradingError(f"round {round_num} has no original audio: {wav_path}")

    prev = acoustic_features(original_wav)
    new_feats = {f for t in expected_new for f, _ in TRAIT_FEATURES.get(t, [])}

    def _check(traits, passes, skip_features=()):
        outcomes = []
        for trait in traits:
            for feat, direction in TRAIT_FEATURES.get(trait, []):
                if feat in skip_features:
                    continue
                delta = _change(feat, feats[feat], prev[feat])
                if not math.isnan(delta):
                    outcomes.append(passes(direction * delta))
        outcomes += [pause_pass[t] for t in traits if t in pause_pass]
        return float(np.mean(outcomes)) if outcomes else math.nan

    retained_only = [t for t in expected_retained if t not in expected_new]
    if math.isnan(feats["rms_mean"]):
        # A silent take fails every acoustic/speaker check instead of dropping out of the mean.
        def scorable(t):
            return t in TRAIT_FEATURES or PAUSE_TRAIT.fullmatch(t)
        if any(scorable(t) for t in retained_only):
            result["retained_acoustic"] = 0.0
        if any(scorable(t) for t in expected_new):
            result["new_trait"] = 0.0
        result["embedding_similarity"] = 0.0
        result["notes"].append("silent take: acoustic and ecapa checks scored 0")
        return _finish(result, round_num, wav_path)

    result["retained_acoustic"] = _check(
        retained_only, lambda signed: signed >= -RETAIN_MAX_REGRESSION, skip_features=new_feats
    )
    result["new_trait"] = _check(expected_new, lambda signed: signed >= NEW_TRAIT_MIN_CHANGE)

    emb = ecapa_embedding(wav_path)
    orig_emb = ecapa_embedding(original_wav)
    if emb is not None and orig_emb is not None:
        result["embedding_similarity"] = float(np.clip(_cosine(emb, orig_emb), 0.0, 1.0))
    else:
        result["notes"].append("ecapa skipped: silent original audio")
    return _finish(result, round_num, wav_path)


def _finish(result, round_num, wav_path):
    subs = [result[k] for k in SUB_SCORES]
    subs = [s for s in subs if not math.isnan(s)]
    if not subs:
        raise GradingError(
            f"retention is NaN for round {round_num} (no sub-score could be computed: no "
            f"measurable acoustic change, no ECAPA embedding, no same_words/fits tag): {wav_path}")
    result["retention_score"] = float(np.mean(subs))
    return result


SUB_SCORES = ("retained_acoustic", "new_trait", "embedding_similarity", "same_words", "duration_fit")


# ---------------------------------------------------------------- lock

def _check_syncnet_setup():
    required = [
        SYNCNET_PYTHON,
        os.path.join(SYNCNET_DIR, "run_pipeline.py"),
        os.path.join(SYNCNET_DIR, "run_syncnet.py"),
        os.path.join(SYNCNET_DIR, "data", "syncnet_v2.model"),
        os.path.join(SYNCNET_DIR, "detectors", "s3fd", "weights", "sfd_face.pth"),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise GradingError(
            "SyncNet setup incomplete, refusing to score Lock. Missing: " + ", ".join(missing)
        )


def _run(cmd, cwd=None, env=None):
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=SYNCNET_TIMEOUT_SEC)
    if proc.returncode != 0:
        raise GradingError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-4000:]}"
        )
    return proc


def wav_duration(wav_path):
    if not os.path.isfile(wav_path):
        raise GradingError(f"missing wav: {wav_path}")
    return float(librosa.get_duration(path=wav_path))


def lse_from_dists(dists):
    """LSE-D / LSE-C / AV offset exactly as SyncNetInstance.evaluate computes
    `minval` / `conf` / `offset`.

    `dists` is one track's (num_frames, 2*vshift+1) distance array from activesd.pckl.
    """
    mdist = np.mean(np.asarray(dists), axis=0)
    vshift = (mdist.shape[0] - 1) // 2
    minidx = int(np.argmin(mdist))
    lse_d = float(mdist[minidx])
    lse_c = float(np.median(mdist) - lse_d)
    return lse_d, lse_c, vshift - minidx


def _syncnet_env():
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(SYNCNET_PYTHON) + os.pathsep + env.get("PATH", "")
    return env


def _video_duration(video_path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", video_path], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def _cache_key(video_path):
    """Cache name for a source video: basename plus size and mtime, so a different file with the
    same name (e.g. a placeholder clip) never reuses another file's cached crops or audio."""
    st = os.stat(video_path)
    return f"{os.path.splitext(os.path.basename(video_path))[0]}_{st.st_size}_{int(st.st_mtime)}"


def _face_tracks_for(video_path, cache_dir=None):
    """SyncNet face detection + tracking + crops of the ORIGINAL video, run once per video and
    cached. Only the audio differs between takes, so the S3FD pass is identical for every take."""
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "evals_hackaton", "syncnet_faces")
    out = os.path.join(cache_dir, _cache_key(video_path))
    if os.path.isfile(os.path.join(out, "pywork", "take", "tracks.pckl")):
        return out
    tmp = out + f".tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    _run([SYNCNET_PYTHON, "run_pipeline.py", "--videofile", os.path.abspath(video_path),
          "--reference", "take", "--data_dir", tmp, "--min_track", str(SYNCNET_MIN_TRACK)],
         cwd=SYNCNET_DIR, env=_syncnet_env())
    if not os.path.isfile(os.path.join(out, "pywork", "take", "tracks.pckl")):
        shutil.rmtree(out, ignore_errors=True)
        os.replace(tmp, out)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def score_lock(wav_path, video_path, original_duration_sec):
    """SyncNet LSE-D/LSE-C of wav_path dubbed onto the ORIGINAL video, plus duration match.

    The generated wav replaces the original video's audio (padded with silence / trimmed
    to the video length), then the stock SyncNet pipeline runs on that muxed file:
    run_pipeline.py (S3FD face detection + tracking + 224x224 face crops) and
    run_syncnet.py (writes per-track distances to pywork/<ref>/activesd.pckl).
    """
    _check_syncnet_setup()
    if not os.path.isfile(video_path):
        raise GradingError(f"missing original video: {video_path}")
    actual = wav_duration(wav_path)
    result = {
        "lse_d": math.nan,
        "lse_c": math.nan,
        "duration_match": abs(actual - float(original_duration_sec)),
        "wav_duration": actual,
        "num_face_tracks": 0,
        "notes": [],
    }

    env = _syncnet_env()
    ref = "take"
    face_dir = _face_tracks_for(video_path)
    with open(os.path.join(face_dir, "pywork", ref, "tracks.pckl"), "rb") as f:
        vidtracks = pickle.load(f)
    with tempfile.TemporaryDirectory(prefix="syncnet_") as work:
        # Same input SyncNet saw before (take audio padded/trimmed to the video length, 16 kHz
        # mono), re-cut per face track and muxed onto the cached face crops of the original video.
        data_dir = os.path.join(work, "syncnet_data")
        crop_dir = os.path.join(data_dir, "pycrop", ref)
        os.makedirs(crop_dir)
        os.makedirs(os.path.join(data_dir, "pywork", ref))
        audio = os.path.join(work, "audio.wav")
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-af",
              f"apad,atrim=0:{_video_duration(video_path):.3f}", "-ac", "1", "-ar", "16000",
              "-acodec", "pcm_s16le", audio], env=env)
        for ii, vt in enumerate(vidtracks):
            frames = vt["track"]["frame"]
            seg = os.path.join(work, f"seg{ii}.wav")
            _run(["ffmpeg", "-y", "-loglevel", "error", "-i", audio,
                  "-ss", "%.3f" % (frames[0] / 25), "-to", "%.3f" % ((frames[-1] + 1) / 25), seg], env=env)
            _run(["ffmpeg", "-y", "-loglevel", "error",
                  "-i", os.path.join(face_dir, "pycrop", ref, "%05d.avi" % ii), "-i", seg,
                  "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy",
                  os.path.join(crop_dir, "%05d.avi" % ii)], env=env)
        common = ["--videofile", video_path, "--reference", ref, "--data_dir", data_dir]
        _run([SYNCNET_PYTHON, "run_syncnet.py", *common,
              "--initial_model", os.path.join("data", "syncnet_v2.model")],
             cwd=SYNCNET_DIR, env=env)
        with open(os.path.join(data_dir, "pywork", ref, "activesd.pckl"), "rb") as f:
            track_dists = pickle.load(f)

    if not track_dists:
        raise GradingError(
            f"SyncNet found no face track in {video_path} (min_track={SYNCNET_MIN_TRACK} frames); "
            "cannot compute LSE-D/LSE-C"
        )
    # Score the longest face track (the on-screen speaker for single-speaker clips).
    main = max(track_dists, key=lambda d: np.asarray(d).shape[0])
    result["lse_d"], result["lse_c"], result["av_offset_frames"] = lse_from_dists(main)
    result["num_face_tracks"] = len(track_dists)
    result["notes"].append(f"av_offset={result['av_offset_frames']}f")
    if len(track_dists) > 1:
        result["notes"].append(f"{len(track_dists)} face tracks, scored longest")
    return result


# ---------------------------------------------------------------- driver

def discover_models(outputs_dir):
    if not os.path.isdir(outputs_dir):
        raise GradingError(f"outputs dir does not exist: {outputs_dir}")
    models = sorted(d for d in os.listdir(outputs_dir)
                    if os.path.isdir(os.path.join(outputs_dir, d)) and not d.startswith("."))
    if not models:
        raise GradingError(f"no model_id folders found in {outputs_dir}")
    return models


def wav_path_for(outputs_dir, model_id, clip_id, round_num):
    return os.path.join(outputs_dir, model_id, clip_id, f"round_{round_num}.wav")


def _fmt(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def video_path_for(clips_dir, task):
    """Original video = the task's `source_file` (relative to the repo root). With an
    explicit --clips-dir the same file name is looked up there instead. Tasks without a
    `source_file` fall back to <clips_dir>/<clip_id>.mp4."""
    src = task.get("source_file")
    if not src:
        return os.path.join(clips_dir or DEFAULT_CLIPS_DIR, f"{task['clip_id']}.mp4")
    if clips_dir:
        return os.path.join(clips_dir, os.path.basename(src))
    return src if os.path.isabs(src) else os.path.join(REPO_ROOT, src)


SUMMARY_COLUMNS = [
    "model_id", "path", "round", "n_rows", "retention_score", "lipsync_lse_d", "lipsync_lse_c",
    "duration_match", "same_words", "fits_duration_rate", "directability_score",
]


def write_summary(detail, summary_path):
    """Cross-model summary: for every model_id x path (literal / director / all), one row per
    round plus an `all` (overall mean) row, models in alphabetical order. Every round is scored
    against the original audio, so round 1 is included in every mean."""
    def mean(vals):
        vals = [v for v in vals if v is not None and not math.isnan(v)]
        return _fmt(float(np.mean(vals))) if vals else ""

    out = []
    for model_id, path in [(m, p) for m in sorted({d["model_id"] for d in detail})
                           for p in ("literal", "director", "all")]:
        rows = [d for d in detail if d["model_id"] == model_id and path in ("all", d["path"])]
        if not rows:
            continue
        groups = [(str(n), [d for d in rows if d["round"] == n])
                  for n in sorted({d["round"] for d in rows})]
        groups.append(("all", rows))
        for label, grp in groups:
            scored = grp
            ret = [d["retention_score"] for d in scored]
            out.append({
                "model_id": model_id, "path": path, "round": label, "n_rows": len(grp),
                "retention_score": mean(ret),
                "lipsync_lse_d": mean(d["lse_d"] for d in grp),
                "lipsync_lse_c": mean(d["lse_c"] for d in grp),
                "duration_match": mean(d["duration_match"] for d in grp),
                "same_words": mean(d["same_words"] for d in grp),
                "fits_duration_rate": mean(d["duration_fit"] for d in grp),
                "directability_score": mean(d["directability"] for d in scored),
            })
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(out)
    logger.info("wrote %d rows to %s", len(out), summary_path)
    return out


def task_script(task):
    return task.get("script") or task.get("line_text")


def task_base_clip_id(task):
    """Shared source clip of a literal/director pair (`base_clip_id`, else clip_id minus the path suffix)."""
    if task.get("base_clip_id"):
        return task["base_clip_id"]
    return re.sub(r"_(literal|director)$", "", task["clip_id"])


def task_path(task):
    """'literal' or 'director' (tasks.json `track`, else round 1's `note_style`)."""
    return task.get("track") or task["rounds"][0].get("note_style") or "literal"


def original_audio_for(video_path, cache_dir=None):
    """The clip's original, pre-instruction audio as 16 kHz mono wav (cached)."""
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "evals_hackaton", "original_audio")
    os.makedirs(cache_dir, exist_ok=True)
    out = os.path.join(cache_dir, _cache_key(video_path) + ".wav")
    if not os.path.isfile(out):
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn", "-ac", "1",
              "-ar", "16000", out])
    return out


def run_all(tasks_json_path, outputs_dir, clips_dir, model_ids, results_path=None,
            summary_path=None, skip_missing=False):
    results_path = results_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
    summary_path = summary_path or os.path.join(os.path.dirname(os.path.abspath(results_path)), "summary.csv")
    if os.path.realpath(results_path) == os.path.realpath(summary_path):
        raise GradingError(f"--results and --summary are the same file: {results_path}")
    with open(tasks_json_path) as f:
        tasks = json.load(f)["tasks"]

    missing, missing_takes = [], []
    for task in tasks:
        video = video_path_for(clips_dir, task)
        if not os.path.isfile(video):
            missing.append(video)
        for model_id in model_ids:
            for rnd in task["rounds"]:
                p = wav_path_for(outputs_dir, model_id, task["clip_id"], rnd["round"])
                if not os.path.isfile(p):
                    missing_takes.append(p)
        tagged = {t for r in task["rounds"]
                  for t in r["expected_retained_traits"] + r["expected_new_traits"]}
        if SAME_WORDS_TRAIT in tagged and not task_script(task):
            missing.append(f"tasks.json script for {task['clip_id']} (needed for same_words)")
    n_takes = len(model_ids) * sum(len(t["rounds"]) for t in tasks)
    if missing_takes and len(set(missing_takes)) >= n_takes:
        raise GradingError(f"no takes found for {', '.join(model_ids)} under {outputs_dir}")
    if missing_takes and skip_missing:
        logger.warning("skipping %d missing takes (--skip-missing)", len(missing_takes))
    else:
        missing += missing_takes
    if missing:
        raise GradingError("missing expected inputs:\n  " + "\n  ".join(sorted(set(missing))))
    _check_syncnet_setup()
    if any(tag == SAME_WORDS_TRAIT or PAUSE_TRAIT.fullmatch(tag)
           for t in tasks for r in t["rounds"]
           for tag in r["expected_retained_traits"] + r["expected_new_traits"]):
        _whisper()  # fail before scoring if Whisper can't load

    rows, detail = [], []
    for model_id in model_ids:
        for task in tasks:
            clip_id = task["clip_id"]
            video = video_path_for(clips_dir, task)
            rounds = sorted(task["rounds"], key=lambda r: r["round"])
            path = task_path(task)
            if not os.path.isfile(video):
                continue
            original_wav = original_audio_for(video)
            for rnd in rounds:
                n = rnd["round"]
                wav = wav_path_for(outputs_dir, model_id, clip_id, n)
                if skip_missing and not os.path.isfile(wav):
                    continue
                logger.info("scoring %s / %s / round %d", model_id, clip_id, n)
                lock = score_lock(wav, video, task["original_duration_sec"])
                ret = score_retention(wav, n, rnd["expected_retained_traits"],
                                      rnd["expected_new_traits"], original_wav,
                                      script=task_script(task),
                                      duration_match=lock["duration_match"],
                                      original_duration_sec=task["original_duration_sec"])
                direct = directability(ret["retention_score"], lock["lse_c"], lock["av_offset_frames"])
                notes = ret["notes"] + lock["notes"] + [
                    f"lock_norm={lock_norm(lock['lse_c'], lock['av_offset_frames']):.4f}"]
                if True:
                    notes.append("sub: " + " ".join(
                        f"{k}={_fmt(ret[k]) or 'n/a'}" for k in SUB_SCORES))
                rows.append({
                    "model_id": model_id,
                    "clip_id": clip_id,
                    "base_clip_id": task_base_clip_id(task),
                    "path": path,
                    "round": n,
                    "retention_score": _fmt(ret["retention_score"]),
                    "lipsync_lse_d": _fmt(lock["lse_d"]),
                    "lipsync_lse_c": _fmt(lock["lse_c"]),
                    "duration_match": _fmt(lock["duration_match"]),
                    "same_words": _fmt(ret["same_words"]),
                    "duration_fit": _fmt(ret["duration_fit"]),
                    "directability_score": _fmt(direct),
                    "notes": "; ".join(notes),
                })
                detail.append({
                    "model_id": model_id, "path": path, "round": n,
                    "retention_score": ret["retention_score"], "lse_d": lock["lse_d"],
                    "lse_c": lock["lse_c"], "duration_match": lock["duration_match"],
                    "same_words": ret["same_words"], "duration_fit": ret["duration_fit"],
                    "directability": direct,
                })
                _write_results(rows, results_path)

    with open(results_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote %d rows to %s", len(rows), results_path)
    write_summary(detail, summary_path)
    return rows


def _write_results(rows, results_path):
    tmp = results_path + ".partial"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, results_path)


def recompute_directability(results_paths):
    """Rewrite directability_score in results CSVs from each row's stored retention_score,
    lipsync_lse_c and av_offset (parsed from notes); nothing else in the row changes."""
    for p in results_paths:
        with open(p) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            m = re.search(r"av_offset=(-?\d+)f", r["notes"])
            if m is None:
                raise GradingError(f"{p}: no av_offset in notes for {r['clip_id']} round {r['round']}")
            if r["retention_score"] in ("", None) or r["lipsync_lse_c"] in ("", None):
                continue
            r["directability_score"] = _fmt(directability(
                float(r["retention_score"]), float(r["lipsync_lse_c"]), int(m.group(1))))
        _write_results(rows, p)
        logger.info("recomputed directability for %d rows in %s", len(rows), p)


def summarize_results(results_paths, summary_path):
    """Merge per-model results CSVs into one summary (no rescoring)."""
    if os.path.realpath(summary_path) in {os.path.realpath(p) for p in results_paths}:
        raise GradingError(f"--summary would overwrite an input results CSV: {summary_path}")
    def num(x):
        return float(x) if x not in ("", None) else math.nan
    detail = []
    for p in results_paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                detail.append({
                    "model_id": r["model_id"], "path": r["path"], "round": int(r["round"]),
                    "retention_score": num(r["retention_score"]), "lse_d": num(r["lipsync_lse_d"]),
                    "lse_c": num(r["lipsync_lse_c"]), "duration_match": num(r["duration_match"]),
                    "same_words": num(r["same_words"]), "duration_fit": num(r["duration_fit"]),
                    "directability": num(r["directability_score"]),
                })
    return write_summary(detail, summary_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=os.path.join(REPO_ROOT, "data", "tasks.json"))
    p.add_argument("--outputs-dir", default=os.path.join(REPO_ROOT, "generation", "outputs"))
    p.add_argument("--clips-dir", help="look up each task's source_file name in this folder "
                   "(default: use source_file as written in tasks.json)")
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "grading", "results.csv"))
    p.add_argument("--summary", help="per-model averages (default: summary.csv next to --results)")
    p.add_argument("--models", nargs="*", help="model_ids to score (default: every folder in outputs-dir)")
    p.add_argument("--skip-missing", action="store_true",
                   help="score the takes that exist instead of failing on missing ones (partial runs)")
    p.add_argument("--summarize", nargs="+", metavar="RESULTS_CSV",
                   help="only merge these results CSVs into --summary (no rescoring)")
    p.add_argument("--recompute-directability", action="store_true",
                   help="with --summarize: first rewrite directability_score in those CSVs from "
                        "their stored retention, LSE-C and av_offset (no rescoring)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.summarize:
            if args.recompute_directability:
                recompute_directability(args.summarize)
            summarize_results(args.summarize, args.summary or os.path.join(
                os.path.dirname(os.path.abspath(args.results)), "summary.csv"))
            return 0
        models = args.models or discover_models(args.outputs_dir)
        run_all(args.tasks, args.outputs_dir, args.clips_dir, models, args.results, args.summary,
                skip_missing=args.skip_missing)
    except GradingError as e:
        logger.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
