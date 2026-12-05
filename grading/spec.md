# Spec — Person C: Grading Pipeline

## Goal
Score every generated round on two pillars — Retention and Lock — and produce a final
results table across all clips, all rounds, all models tested.

## Inputs
- `generation/outputs/<model_id>/<clip_id>/round_<n>.wav` (from Person B) — at least 2 model_ids
- `data/clips/<clip_id>.mp4` (original locked video, from Person A)
- `data/tasks.json` (expected_retained_traits / expected_new_traits per round)

## Build this
`grading/score.py` with roughly this shape:

```python
def score_retention(wav_path: str, round_num: int, expected_retained: list[str],
                     expected_new: list[str], prior_wav_paths: list[str]) -> float:
    """
    Checks whether acoustic/embedding traits from prior rounds persist in this round's
    audio, and whether this round's new trait is present.
    - librosa: pitch/F0 (pyin), RMS energy, speaking rate, compared across rounds
    - SpeechBrain ECAPA-TDNN: speaker/emotion embedding cosine similarity between this
      round's audio and prior rounds', to check nothing got overwritten
    Returns a 0-1 retention score (or a dict of sub-scores if that's cleaner to defend
    in the writeup — prefer dict, collapse to one number only for the summary table).
    """

def score_lock(wav_path: str, video_path: str, original_duration_sec: float) -> dict:
    """
    - SyncNet LSE-D / LSE-C between wav_path and video_path
    - duration_match: abs(actual_wav_duration - original_duration_sec)
    Returns {"lse_d": ..., "lse_c": ..., "duration_match": ...}
    """

def run_all(tasks_json_path: str, outputs_dir: str, clips_dir: str, model_ids: list[str]) -> None:
    """
    Iterates every model_id, every clip, every round, calls score_retention + score_lock,
    writes results.csv with one row per model_id x clip_id x round.
    """
```

Build and test this against dummy/silent wav files first so you're not blocked waiting on
Person B's real ElevenLabs output — swap in real files from generation/outputs/ once they exist.

## Output contract
`grading/results.csv` with exactly these columns:
`model_id,clip_id,base_clip_id,path,round,retention_score,lipsync_lse_d,lipsync_lse_c,duration_match,same_words,duration_fit,directability_score,notes`

`path` is the task's `track` (`literal` | `director`). `grading/summary.csv` has one row per
model_id x path (`literal`, `director`, `all`) x round (`1`, `2`, `3`, `all`).

## Two-path change: retention vs. the original clip
Each of the 6 takes per clip (3 literal + 3 director) is scored against the clip's ORIGINAL,
pre-instruction audio (extracted from the source video), not against the previous round:
librosa feature changes, ECAPA similarity and the pause baseline all use the original audio.
Round 1 is therefore an earned score, no longer a fixed 1.0 baseline. Pause scoring, duration
tolerance, same_words contraction normalization and Lock are unchanged. Lock runs SyncNet's face
detection once per original video (cached) and re-muxes each take's audio onto those face crops,
which is the same input the per-take pipeline produced.

## Acceptance criteria
- [ ] Scorer runs end-to-end with one command: `python grading/score.py`
- [ ] Produces one row per model_id per clip per round (at least 2 models x 3 rounds per clip)
- [ ] Results clearly comparable across model_id so a reader can see which model degrades faster
- [ ] Retention for every round (including round 1) is measured against the original clip audio
- [ ] Lock scores (LSE-D/LSE-C/duration_match) computed against the ORIGINAL video every
      round, not against round 1's output — this is the whole point of the eval
- [ ] Script fails loudly (not silently) if an expected wav file is missing, so gaps in
      Person B's output are visible immediately

## Do not touch
data/, generation/, writeup/ (read generation/outputs/ and data/, never write to either)

## Lock offset penalty
`lock_norm = clip((lipsync_lse_c - FLOOR) / (CEIL - FLOOR), 0, 1) * max(0, 1 - |av_offset| / 15)`, so a take that
only syncs after SyncNet shifts it N frames loses N/15 of its lock credit (zero at 15 frames = 0.6 s).
`av_offset` is the `av_offset=<n>f` entry in each row's notes. Existing results CSVs can be updated without
rescoring: `python grading/score.py --summarize grading/results_*.csv --recompute-directability --summary grading/summary.csv`
rewrites only `directability_score` (the `lock_norm=` note in older rows still shows the pre-penalty value).
