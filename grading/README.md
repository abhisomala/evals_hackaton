# Person C — Grading pipeline

Owns everything in this folder. Do not touch /data or /generation.

## What to build
Reads ../generation/outputs/<clip_id>/round_<n>.wav and scores each round against:

1. Retention — did the model keep every prior round's instruction while applying the new one.
   - librosa: pitch/F0 (pyin), RMS energy, speaking rate
   - SpeechBrain ECAPA-TDNN: speaker/emotion embedding cosine similarity
   - Compare against ../data/tasks.json's expected_retained_traits / expected_new_traits per round

2. Lock — did it still fit the original video (../data/clips/<clip_id>.mp4).
   - SyncNet-style lip-sync score (LSE-D / LSE-C)
   - Duration match against original_duration_sec in tasks.json

## Output contract
results.csv with columns:
clip_id, round, retention_score, lipsync_lse_d, lipsync_lse_c, duration_match, notes

## Build order
Write the scorer against placeholder/dummy wav files first so you're not blocked waiting on
Person B's real generation output. Swap in real files from ../generation/outputs/ once they exist.

## Running
```
python grading/score.py                    # real data: generation/outputs/<model_id>/<clip_id>/round_<n>.wav
python grading/test_targeted.py            # 13 targeted Retention checks, one per code path
python grading/make_placeholders.py        # builds grading/placeholder/ (gitignored) test inputs
python grading/score.py --outputs-dir grading/placeholder/outputs \
    --clips-dir grading/placeholder/clips --results grading/placeholder/results.csv
```
Every folder in `generation/outputs/` is treated as a model_id (override with `--models`).
The script exits non-zero and lists every missing wav/mp4 before scoring anything.

Requirements: `pip install -r requirements.txt -r grading/requirements.txt` (Whisper + jiwer),
plus SyncNet at `../syncnet_python/`
(weights from `download_model.sh`) with its conda env from `environment-cpu.yml`.
Override paths with `SYNCNET_DIR` / `SYNCNET_PYTHON` (default `~/miniforge3/envs/syncnet/bin/python`).
Whisper model: `WHISPER_MODEL` (default `base.en`). `make_placeholders.py` also needs `espeak-ng`.

## Metrics
- **retention_score** (0-1): round 1 = 1.0 baseline (flagged in notes). Round n>1 = mean of
  `retained_acoustic` (retained-trait features did not regress >10% vs round n-1; features a
  new trait targets are exempt), `new_trait` (new-trait features moved >=5% the expected way
  vs round n-1), `embedding_similarity` (mean ECAPA-TDNN cosine to all prior rounds), plus,
  when tagged, `same_words` and `duration_fit` (below). Sub-scores are in notes. Trait ->
  feature map is `TRAIT_FEATURES` in score.py (`louder`/`quieter` = RMS up/down,
  `higher_pitch`/`lower_pitch` = mean F0 up/down); unmapped tags are flagged.
  - `same_words`: Whisper transcript vs the task's `script`, scored `max(0, 1 - WER)` (jiwer,
    lowercased, punctuation stripped). Silent takes are not transcribed (WER = 1).
  - `fits_original_duration`: `duration_fit` = 1 if Lock's `duration_match` <= 0.25 s
    (~6 frames at 25 fps, ~10% of a 2.4-3.3 s clip), else 0.
  - In round 1 both are computed and written to notes, but retention_score stays 1.0.
  - A silent round n>1 scores 0 on `retained_acoustic`, `new_trait` and `embedding_similarity`
    (instead of dropping them as NaN, which would let on-time silence outrank a spoken take).
  - A round n>1 with no computable sub-score (all NaN) raises an error instead of writing a blank.
  - `pause_after_<word>` is intentionally not scored: notes say `pause_after_<word>: not
    scored, deferred` (needs word timestamps).
- **lipsync_lse_d / lipsync_lse_c**: the wav is muxed onto the ORIGINAL clip video, then
  SyncNet `run_pipeline.py` + `run_syncnet.py` run on it; LSE-D/LSE-C are recomputed from
  `activesd.pckl` exactly as `SyncNetInstance.evaluate` does (lower D / higher C = better sync).
  AV offset (frames) goes in notes.
- **duration_match**: `abs(wav_duration - original_duration_sec)` in seconds (0 = perfect).
