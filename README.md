# Locked-Take Direction

## Thesis
Dubbing models are graded on a single pass: script in, dub out, matched to video once.
Real ADR (looping) is never one pass. A director gives a note, the actor redoes the line,
the note has to compound with every note before it, and the performance can never fall out
of sync with the same locked picture. No existing benchmark tests whether a model can survive
that loop: retain every prior instruction while adding new ones, across multiple rounds,
without ever breaking lip-sync or duration against the fixed video.

Why this is novel: single-pass dubbing-with-video-fit (EmoDubber, InstructDubber, FunCineForge,
TA-Dubbing, VOX-DUB, EdiDub) is a mature subfield. Multi-round compounding voice revision
(Step-Audio-Edit, DialInstruct-TTS, SpeechEditBench, Audio MultiChallenge) is a mature subfield,
but audio-only. Nobody has put a persistent video lock inside the multi-round loop. Real
ADR/looping workflows (e.g. sync.so's actual 3-round QC process: visual dubbing pass -> near-final
frame -> final delivery) prove this is the literal real-world task. Software hasn't caught up.

## Two scored pillars, every round
1. **Retention** — did the model keep every prior round's instruction while applying the new
   one, or did it overwrite/forget. Scored with librosa (pitch/F0, RMS energy, speaking rate)
   and SpeechBrain ECAPA-TDNN (speaker/emotion embedding similarity) against what each round demanded.
2. **Lock** — did it still fit the original video. SyncNet-style lip-sync score (LSE-D/LSE-C)
   plus duration match against the original clip, every round, not just the first.

A model can pass round 1 and still fail the eval by round 3 if instructions degrade or
sync drifts as edits stack.

## Repo ownership — DO NOT edit outside your folder
- `data/` — Person A owns. tasks.json + source clips.
- `generation/` — Person B owns. Calls ElevenLabs per round per clip, writes to `generation/outputs/`.
- `grading/` — Person C owns. Reads `generation/outputs/`, writes `grading/results.csv`.
- `writeup/` — whoever's free at the end. Pulls from this README almost verbatim.

## Data sources
- RAVDESS (CC BY-NC-SA, 24 actors, video+audio, via Zenodo)
- CREMA-D (ODbL v1.0, 91 actors, 7442 clips, more permissive)
Cite both in the writeup.

## Interface contract (lock this, don't change mid-build)
- `data/tasks.json` — schema below. Only Person A writes this file.
- `generation/outputs/<model_id>/<clip_id>/round_<n>.wav` — exact naming Person B commits to.
  Person C's scorer is written against this pattern from the start.
- `grading/results.csv` — columns: model_id, clip_id, round, retention_score, lipsync_lse_d,
  lipsync_lse_c, duration_match, notes

## Models tested
Anchor: `eleven_v3` (ElevenLabs direct) and `gpt-4o-mini-tts` (OpenAI direct) — both have real
directed-instruction control, native APIs, build/prove the pipeline on these first.
Stretch (via Vercel AI Gateway credit, add only if time remains): Fish Audio `s1`, xAI `grok-tts`,
a Gemini TTS model. Verify the gateway passes through instruction/tag params before trusting a
stretch model's results — see generation/spec.md for the exact check.
This satisfies the rubric's "results that separate models" criterion.

## Stack
ElevenLabs v3 (generation, directed via audio tags) · SpeechBrain ECAPA-TDNN (retention/identity)
SyncNet (lip-sync lock) · librosa (duration/pace/acoustic features)
