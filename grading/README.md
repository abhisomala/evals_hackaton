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
python grading/test_targeted.py            # 16 targeted checks, one per code path
python grading/make_placeholders.py        # builds grading/placeholder/ (gitignored) test inputs
python grading/score.py --outputs-dir grading/placeholder/outputs \
    --clips-dir grading/placeholder/clips --results grading/placeholder/results.csv
```
Every folder in `generation/outputs/` is treated as a model_id (override with `--models`).
The original video is each task's `source_file` from tasks.json (e.g.
`data/clips/1052_IOM_SAD_XX.mp4`); `--clips-dir` looks the same file name up elsewhere.
Besides `results.csv`, the run writes `summary.csv` next to it, the cross-model comparison:
for every model_id (alphabetical) one row per round plus an `all` row with that model's overall
mean. A new model folder in `generation/outputs/` gets its own block on the next run with no
code change. Retention `all` excludes the round-1 baseline (see "Round 1" below).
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
    lowercased, punctuation stripped). Contractions are expanded on both the script and the
    transcript first ("I'm" = "I am", "We'll" = "We will", "don't" = "do not"), so choosing
    the long form is not a word error; a dropped word still is. Possessive 's is left alone.
    Silent takes are not transcribed (WER = 1).
  - `fits_original_duration`: `duration_fit` = 1 if Lock's `duration_match` <=
    `max(0.5 s, 15% of original_duration_sec)`, else 0 (why: "Duration tolerance" below).
    `duration_match` itself is unchanged and stays the continuous distance.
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

## Reference run on the real clips (no TTS output needed)
`python grading/make_reference.py` builds three stand-in "models" from the 20 real CREMA-D
clips; scoring them gives the ceiling and floor to read real model scores against
(`reference/results.csv`, `reference/summary.csv`, 180 rows):

| stand-in | LSE-D (lower = better) | LSE-C (higher = better) | duration_match | same_words | fits |
|---|---|---|---|---|---|
| `original_audio` (the clip's own sound) | 8.56 (6.8-10.3) | 5.04 (2.9-7.7) | 0.01 s | 0.988 | 100% |
| `other_actor` (same line, another actor, untouched) | 11.60 (9.7-14.8) | 2.94 (1.4-5.8) | 0.36 s | 1.000 | 70% |
| `silence` | 12.77 (11.0-15.5) | 0.82 (0.2-1.5) | 0.00 s | 0.000 | 100% |

What this showed:
- SyncNet found exactly one face track on all 20 real clips with `--min_track 25` and the stock
  `min_face_size`; no threshold was changed. (Clips are 29.97 fps, 71-99 frames; SyncNet resamples to 25 fps.)
- Even the true soundtrack only reaches LSE-D ~8.6 / LSE-C ~5.0 on this footage, and a correct
  but unsynced human dub is close to silence on LSE-D (11.6 vs 12.8). Expect real TTS takes
  near 11-13; LSE-C (2.9 vs 0.8) separates "speech that roughly fits" from "nothing" better.
- `av_offset` is +-0-1 frames for the true audio and anywhere in +-15 for the other two, so it is
  only meaningful when LSE-C is high.
- Whisper `base.en` got 19/20 real recordings exactly; on cremad_16 it dropped the leading
  "We'll" (heard "Stop in a couple of minutes"; with contractions expanded that is 2 of 8
  words, WER 0.25).
- Trait checks are not meaningful here (all three rounds are the same audio).

### Duration tolerance: why `max(0.5 s, 15%)`
The threshold comes from the `other_actor` rows above: 20 human actors reading the same line as
the clip, with no instruction to match its length. That is the natural spread of a correct
reading, so a pass/fail flag has to sit inside it to say anything.
- Their distance from the clip: median 0.30 s (10% of the clip), 75th percentile 0.64 s, max 0.87 s.
- The first threshold, 0.25 s, failed 11 of 20 of these human readings (55%). A flag that most
  correct human readings fail does not separate "fits" from "does not fit".
- At 0.5 s, 14 of 20 pass (70%); the 6 that fail are 0.63-0.87 s off, about a quarter of the
  clip, which is visibly too long or short on screen. The clip's own audio passes 20 of 20.
- The 15% term keeps the tolerance proportional on longer clips. It takes over above 3.33 s;
  every current clip is 2.38-3.32 s, so today the tolerance is 0.5 s for all 20.

### Round 1 is a baseline by design
Retention measures whether a round keeps what earlier rounds established, and whether its new
trait moved relative to the previous round. Round 1 has no previous round, so neither can be
measured: its `retention_score` is fixed at 1.0, flagged `round 1 baseline (nothing to retain)`
in notes, and left out of each model's `all` retention mean so it cannot inflate it. This is a
property of the benchmark, not a gap in the scorer. Round 1 is still fully scored on Lock
(LSE-D, LSE-C, duration_match), `same_words` and `fits_original_duration`.

## `eleven_v3` (60 takes, `results.csv` / `summary.csv`)
Exit 0, 60 rows, one face track per clip, no silent or missing takes. Only one model folder
exists so far.

| round | retention | LSE-D | LSE-C | duration_match | same_words | fits |
|---|---|---|---|---|---|---|
| 1 | 1.00 (baseline) | 12.13 | 3.31 | 0.76 s | 0.994 | 40% |
| 2 | 0.688 | 12.50 | 3.08 | 0.57 s | 0.994 | 35% |
| 3 | 0.742 | 12.96 | 2.63 | 0.38 s | 1.000 | 70% |
| all | 0.715 | 12.53 | 3.01 | 0.57 s | 0.996 | 48% |

Read against the reference table above:
- **Lock:** LSE-D 12.5 is at the silence floor (12.8) and LSE-C 3.0 matches an unsynced human dub
  (2.9); `av_offset` is scattered over +-15 frames. The takes are speech that is not lip-synced,
  as expected for TTS that never sees the video. LSE-D gets slightly worse each round.
- **Duration:** 46 of 60 takes are shorter than the clip (round 1 mean 2.02 s vs 2.75 s). This is
  the model: ElevenLabs is not sent a target duration (see `generation/README.md`). 29 of 60 fit
  the tolerance, against 70% for human re-readings.
- **Words:** 58 of 60 exact. cremad_11 r1/r2 drop the leading "We" ("will stop...", WER 0.125;
  Whisper `small.en` hears the same). cremad_14 r3 says "I am" for "I'm", which no longer costs
  anything. No bracketed tag was spoken aloud.
- **New traits (signed change vs previous round, pass at +5%):** `higher_pitch` 8/8 (median +23% F0),
  `quieter` 5/6 (+17%), `lower_pitch` 3/6 (+7%), `louder` 1/6 (median RMS -11%; spectral centroid
  and F0 do not rise either). The `louder` misses are far from the threshold, so they are a real
  model miss (or level normalisation), not a tuning artefact.
- **Retained traits (pass if no more than 10% regression):** `lower_pitch` 10/11, `louder` 11/14,
  `higher_pitch` 6/8, `quieter` 5/8.
- **ECAPA:** rounds of the same clip score 0.60 (0.37-0.80). On the real clips the same actor in a
  different emotion scores 0.39 and different actors 0.06, so 0.60 means "same voice"; used raw
  as a sub-score it pulls retention_score down even when the voice is consistent.
- `pause_after_<word>` is deferred on 39 rows.
