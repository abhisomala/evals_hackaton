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
