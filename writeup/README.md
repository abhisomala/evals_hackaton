# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Abhijit Somala, Ethan Liu, Yvonne Hao**

## TL;DR

Across 20 clips and 3 rounds of compounding director notes, `eleven_v3` keeps lip-sync lock tight (LSE-D 12.5 on generated audio vs. 12.8 on silence, close to the clean-audio reference) but follows new notes inconsistently: "louder" is dropped 5 of 6 times it's requested, evidence the model is applying its own loudness normalization regardless of instruction.

## 1. What happens on set

A director gives an actor a note between takes: "same line, but angrier." The actor doesn't start over, they carry everything from the last take and layer the new note on top. Three takes in, they're holding three notes at once while still hitting the same mark, the same line, the same timing. This is a basic skill for a human performer. We wanted to know if it's a skill for a TTS model too.

![Pipeline: a generated take gets scored two ways, Retention against the note history, Lock against the original video's timing](../pipeline.png)
*Figure 1. Each round's generated audio is scored for Retention (did it keep accumulating the right acoustic traits) and Lock (does it still sync to the original, untouched video). The two scores combine into a single Directability Score.*

## 2. Related work

[unchanged — comparison table against VoiceCodeBench, InstructTTSEval, movie-dubbing evals, and multi-turn instruction-following evals Meeseeks and Audio MultiChallenge]

## 3. Task Design

**Data.** 20 clips drawn from CREMA-D: 3 actors, the 3 longest sentences, 3 emotions.

**Task.** Each clip gets 3 rounds of director notes. Each round's instruction text restates every note from the rounds before it, so the model always has the full note history in front of it, it is never asked to recall something it wasn't told this call.

| Round | Instruction given to the model |
|---|---|
| 1 | Base note (e.g. "say this angrier") |
| 2 | Round 1's note, plus a new note (e.g. "...and also quieter") |
| 3 | Round 1 + 2's notes, plus a new note (e.g. "...and also slower") |

**Notes.** Timing is tested two ways: how closely the take's total duration matches the original, and (new) whether a requested pause actually lands where it was asked for.

**Lock: lip-sync to the original take.** Every generated take gets muxed onto the *original, unedited* video and scored with SyncNet (LSE-D / LSE-C), the same lip-sync metric used in dubbing and talking-head literature. This checks whether the new audio still fits the mouth movements that were already filmed, not whether the model can generate a video.

**Directed vs. prompted.** Half the notes are literal ("speak louder"), half are director-style ("give me more energy"). We do not grade these on different thresholds; both go through the same Retention and Lock scoring. Any gap between how well the model follows literal vs. director notes is reported as a finding, not built into the grader.

**Expected outcomes.** [unchanged]

## 4. Grader

**Retention.** Each round is scored against the round immediately before it, using librosa acoustic features (pitch, energy, rate) plus a SpeechBrain ECAPA-TDNN speaker-embedding similarity, and a Whisper transcript check (`same_words`, word-error rate with contraction normalization, e.g. "it's" vs. "it is" no longer counts as a miss) that confirms the model didn't quietly rewrite the line while chasing the new note. Round 1 has no prior round to compare against, so its `retention_score` is fixed at 1.0 as a baseline, not an earned score. `duration_fit` checks the take's total length against the original clip within a tolerance.

**Pause scoring.** For notes that ask for a pause at a specific word (e.g. "pause after 'way'"), we get word-level timestamps from Whisper and then measure the actual silence level in the audio around that word's boundary, rather than just the gap between Whisper's word timestamps. On this dataset the raw inter-word gaps were near-zero on 58 of 60 takes regardless of whether a pause was requested, so timestamps alone can't tell a real pause from TTS's normal word spacing; measuring silence directly can.

**Lock.** Lip-sync is scored by muxing the generated audio onto the original video and running SyncNet to get LSE-D (distance, lower is better) and LSE-C (confidence, higher is better), plus a continuous `duration_match` against the original clip length.

**Directability score.** A single headline number, the mean of `retention_score` and a normalized lock score, `lock_norm = clip((LSE-C - 0.82) / (5.04 - 0.82), 0, 1)`. The anchors come from the reference run: 0.82 is silence's raw LSE-C, 5.04 is the average LSE-C of a take matched to its own original soundtrack.

## 5. Results

**Status (2026-12-05 17:18 EST):** `eleven_v3` complete (54/54); `eleven_v4` complete (54/54); `step-audio-editx` partial (16/54); `indextts2` complete (54/54).

Two-path run on `data/tasks.json` (9 CREMA-D clips × literal/director paths × 3 rounds = 54 takes per model). Every take is scored against the clip's original audio (retention) and the original video (Lock), so round 1 is scored too, unlike the single-path table it replaces. Means are over all scored rounds; per-round numbers are in `grading/summary.csv`.

| Model | Path | Takes scored | Retention | Directability | LSE-C | same_words | Fits duration |
|---|---|---|---|---|---|---|---|
| `eleven_v3` | literal | 27/27 | 0.638 | 0.561 | 2.92 | 1.00 | 0.52 |
| `eleven_v3` | director | 27/27 | 0.632 | 0.563 | 2.94 | 1.00 | 0.52 |
| `eleven_v3` | all | 54/54 | 0.635 | 0.562 | 2.93 | 1.00 | 0.52 |
| `eleven_v4` | literal | 27/27 | 0.634 | 0.552 | 2.83 | 1.00 | 0.56 |
| `eleven_v4` | director | 27/27 | 0.653 | 0.557 | 2.78 | 1.00 | 0.59 |
| `eleven_v4` | all | 54/54 | 0.643 | 0.555 | 2.80 | 1.00 | 0.57 |
| `step-audio-editx` (partial) | literal | 9/27 | 0.665 | 0.578 | 2.92 | 0.99 | 0.56 |
| `step-audio-editx` (partial) | director | 7/27 | 0.651 | 0.605 | 3.30 | 0.93 | 0.29 |
| `step-audio-editx` (partial) | all | 16/54 | 0.659 | 0.590 | 3.09 | 0.96 | 0.44 |
| `indextts2` | literal | 27/27 | 0.665 | 0.719 | 5.09 | 1.00 | 0.70 |
| `indextts2` | director | 27/27 | 0.683 | 0.714 | 4.71 | 1.00 | 0.67 |
| `indextts2` | all | 54/54 | 0.674 | 0.717 | 4.90 | 1.00 | 0.69 |

Rows marked (partial) cover only the takes scored so far and will change; models with no scored rows have no numbers.

## 6. Limitations

- We don't apply any loudness normalization ourselves; the `louder` note's 5/6 failure rate is evidence the model (or ElevenLabs' API) is normalizing output loudness regardless of instruction, not evidence our grader is miscalibrated.
- `note_style` (literal vs. director) is tracked in the task data and reported as a post-hoc comparison, but the grader does not apply a different threshold for either style.
- Duration tolerance is a flat 0.5s for this dataset. We tried a percentage-based tolerance first; because every clip here is under 3.33s, a 15%-of-duration tolerance never exceeded the 0.5s floor anyway, so we simplified to the flat value. This raised the human re-reading pass rate from 45% (at 0.25s) to 70%.
- `same_words` (our WER-based transcript check) originally flagged contractions like "it's" vs. "it is" as mismatches; normalizing contractions before comparing removed a class of false positives that weren't actual script deviations.
- Round 1's `retention_score` is a fixed 1.0 baseline, not an earned score, there's no prior round to compare it against. Any "drop" from round 1 to round 2/3 should be read as a drop from a perfect baseline, not from a measured peak.
- This is a single-model result (`eleven_v3`); we have not yet compared against a second model.
- Each round's instruction explicitly restates every prior note. This eval tests whether a model can follow a compounding set of *explicit* instructions in a single prompt, not whether it can recall notes it was never given in the current call. ElevenLabs' TTS API is stateless per request, so testing unprompted cross-call memory isn't meaningful here; that would be a different eval, built on a session-based model. Audio MultiChallenge and Meeseeks test multi-turn instruction-following the same way, via explicit context, not raw recall.

## 7. Future Work

- Open-ended notes (no fixed vocabulary of traits)
- More rounds, and reversal notes ("undo the slower, keep the quieter")
- More actors and languages

## 8. Reproducibility

```
python generation/generate.py --tasks data/tasks.json --model eleven_v3 --out generation/outputs/
python grading/score.py --generated generation/outputs/ --tasks data/tasks.json --out grading/results.csv
```

SyncNet setup: [unchanged — install/weights note]

Outputs: `grading/results.csv` (per-take scores), `grading/summary.csv` (per-model aggregates), `data/spec.md` (schema).

## Data sources and licenses

- RAVDESS: CC BY-NC-SA
- CREMA-D: ODbL v1.0

## References

[EmoDubber / InstructDubber citations — pending from teammate's search, not yet filled]
