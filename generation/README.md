# Person B — Generation pipeline

Owns everything in this folder. Do not touch /data or /grading.

## What to build
A script that, for each clip in ../data/tasks.json, runs through its rounds in order and
calls ElevenLabs v3 to generate the dub for that round. Round 2+ must be conditioned on the
prior round's instruction history (pass prior audio/context so the model can compound, not
just the latest instruction alone).

## Output contract — exact, don't deviate
outputs/<clip_id>/round_<n>.wav

e.g. outputs/ravdess_01/round_1.wav, outputs/ravdess_01/round_2.wav, outputs/ravdess_01/round_3.wav

Person C's scorer is already being written against this exact path pattern. If you change it,
tell C immediately.

## Notes
- Use audio tags / voice_settings in eleven_v3 for directed emotional control.
- Keep a log of what instruction text + prior context you actually sent per round, in
  outputs/<clip_id>/generation_log.json — this is what lets you debug drift later.
