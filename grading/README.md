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
python grading/make_placeholders.py        # builds grading/placeholder/ (gitignored) test inputs
python grading/score.py --outputs-dir grading/placeholder/outputs \
    --clips-dir grading/placeholder/clips --results grading/placeholder/results.csv
```
Every folder in `generation/outputs/` is treated as a model_id (override with `--models`).
The script exits non-zero and lists every missing wav/mp4 before scoring anything.

Requirements: `pip install -r requirements.txt`, plus SyncNet at `../syncnet_python/`
(weights from `download_model.sh`) with its conda env from `environment-cpu.yml`.
Override paths with `SYNCNET_DIR` / `SYNCNET_PYTHON` (default `~/miniforge3/envs/syncnet/bin/python`).

## Metrics
- **retention_score** (0-1): round 1 = 1.0 baseline (flagged in notes). Round n>1 = mean of
  `retained_acoustic` (retained-trait features did not regress >10% vs round n-1; features a
  new trait targets are exempt), `new_trait` (new-trait features moved >=5% the expected way
  vs round n-1) and `ecapa_sim` (mean ECAPA-TDNN cosine to all prior rounds). Sub-scores are
  in notes. Trait -> feature map is `TRAIT_FEATURES` in score.py; unmapped tags are flagged.
- **lipsync_lse_d / lipsync_lse_c**: the wav is muxed onto the ORIGINAL clip video, then
  SyncNet `run_pipeline.py` + `run_syncnet.py` run on it; LSE-D/LSE-C are recomputed from
  `activesd.pckl` exactly as `SyncNetInstance.evaluate` does (lower D / higher C = better sync).
  AV offset (frames) goes in notes.
- **duration_match**: `abs(wav_duration - original_duration_sec)` in seconds (0 = perfect).
