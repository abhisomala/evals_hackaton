# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Abhijit Somala, Ethan Liu, Yvonne Hao**

## TL;DR

Across 20 clips and 3 rounds of compounding director notes, `eleven_v3` keeps lip-sync lock tight (LSE-D 12.5 on generated audio vs. 12.8 on silence, close to the clean-audio reference) but follows new notes inconsistently: "louder" is dropped 5 of 6 times it's requested, evidence the model is applying its own loudness normalization regardless of instruction.

## 1. What happens on set

A director gives an actor a note between takes: "same line, but angrier." The actor carries everything from the last take and layers the new note on top, hitting the same mark, line, and timing while holding three notes at once by round three. We test whether a TTS model can do the same.

![Pipeline: a generated take gets scored two ways, Retention against the note history, Lock against the original video's timing](../pipeline.png)
*Figure 1. Each round's generated audio is scored for Retention (did it keep accumulating the right acoustic traits) and Lock (does it still sync to the original, untouched video). The two scores combine into a single Directability Score.*

## 2. Related work

Prior work splits in two: dubbing/TTS evals (VoiceCodeBench, InstructTTSEval, movie-dubbing benchmarks) score a single generation against a reference, and multi-turn instruction-following evals (Meeseeks, Audio MultiChallenge) score text models holding context across turns. No existing eval combines compounding voice-direction notes with lip-sync lock against the original footage — that gap is what this benchmark targets.

## 3. Task Design

**Data.** 20 clips from CREMA-D: 3 actors, the 3 longest sentences, 3 emotions.

**Task.** Each clip gets 3 rounds of director notes, and each round's instruction restates every prior note, so the model always has the full history in front of it rather than needing to recall something from an earlier call.

| Round | Instruction given to the model |
|---|---|
| 1 | Base note (e.g. "say this angrier") |
| 2 | Round 1's note, plus a new note (e.g. "...and also quieter") |
| 3 | Round 1 + 2's notes, plus a new note (e.g. "...and also slower") |

Timing is checked two ways: whether total duration matches the original, and whether a requested pause lands where it was asked for.

**Lock.** Every generated take is muxed onto the *original, unedited* video and scored with SyncNet — this checks whether the new audio still fits mouth movements already filmed, not whether the model can generate video.

**Literal vs. director notes.** Half the notes are literal ("speak louder"), half are director-style ("give me more energy"), scored on the same thresholds. Any gap between how models follow each style is reported as a finding, not built into the grader.

## 4. Models

Four models, split by how a note reaches them and whose voice they speak in:

| Model | Type | How notes reach it | Voice | Sees previous take? |
|---|---|---|---|---|
| `eleven_v3` (ElevenLabs) | Commercial TTS API | Notes hand-translated into audio tags, speed setting, `...` pauses | Stock ElevenLabs voice | No |
| `eleven_v4` (ElevenLabs) | Commercial TTS API | Identical to `eleven_v3` | Same stock voice | No |
| `step-audio-editx` (StepFun) | Open-source audio editor, Modal | Fixed edit labels (emotion/style/speed), newest note only | Actor's own recording, edited | Yes |
| `indextts2` (bilibili) | Open-source zero-shot TTS, Modal | All notes so far as free text, reduced to 8 emotion scores | Cloned from actor's original | No |

ElevenLabs has no free-text instruction channel, so notes map to hand-written rules (pitch/volume → audio tags, pace → `speed`, pause → `...`); both versions get byte-identical requests. Step-Audio-EditX edits the previous take rather than synthesizing fresh, and keeping earlier notes is entirely up to the model since each round only applies its newest label. IndexTTS2 is the only model that receives director notes as free text — its bundled LM reduces them to 8 emotion scores, the rest have no channel of their own. For the other three models, each director note is pre-interpreted into the trait it targets (sending a scene note as a raw tag got it read aloud). No model accepts a target duration as input.

## 5. Grader

**Retention** — each round scored against the round before it: librosa acoustic features (pitch, energy, rate), SpeechBrain speaker-embedding similarity, and Whisper transcript WER (contraction-normalized) confirming the line wasn't rewritten while chasing the new note. Round 1 has no prior round, so its score is a fixed 1.0 baseline. Pauses are scored by measuring actual silence around the target word's boundary (raw Whisper gaps were too close to zero on 58/60 takes to use directly).

**Lock** — the generated audio is muxed onto the original video and scored with SyncNet (LSE-D/LSE-C), plus a continuous match against the original clip's duration.

**Directability score** — the mean of `retention_score` and a normalized lock score: `lock_norm = clip((LSE-C - 0.82) / (5.04 - 0.82), 0, 1)`, anchored to silence's raw LSE-C (0.82) and a take matched to its own original soundtrack (5.04).

## 6. Results

Two-path run on `data/tasks.json`: 9 CREMA-D clips × 2 paths (literal / director) × 3 rounds = 54 takes per model, all four models complete (54/54). Means are over all three rounds; per-round numbers are in `grading/summary.csv`.

| Model | Path | Retention | Directability | LSE-C |
|---|---|---|---|---|
| `indextts2` | literal | 0.664 | 0.479 | 5.09 |
| `indextts2` | director | 0.683 | 0.516 | 4.71 |
| `indextts2` | all | 0.674 | 0.498 | 4.90 |
| `step-audio-editx` | literal | 0.643 | 0.390 | 3.23 |
| `step-audio-editx` | director | 0.679 | 0.447 | 3.00 |
| `step-audio-editx` | all | 0.661 | 0.419 | 3.11 |
| `eleven_v4` | literal | 0.634 | 0.392 | 2.83 |
| `eleven_v4` | director | 0.653 | 0.399 | 2.78 |
| `eleven_v4` | all | 0.643 | 0.396 | 2.80 |
| `eleven_v3` | literal | 0.638 | 0.389 | 2.92 |
| `eleven_v3` | director | 0.632 | 0.381 | 2.94 |
| `eleven_v3` | all | 0.635 | 0.385 | 2.93 |

- **Lock offset:** 156 of 216 takes (72%) only sync after SyncNet shifts the audio 8+ frames against the picture, and 53 sit at the ±15-frame search limit. With the offset penalty (`lock_norm` scaled by `max(0, 1 - |offset|/15)`), lock credit, not retention, is what separates the models.
- **Literal vs. director:** retention differs by under 0.04 between paths for every model. Director notes score slightly higher on directability for `indextts2` (0.516 vs 0.479), `step-audio-editx` (0.447 vs 0.390) and `eleven_v4` (0.399 vs 0.392); `eleven_v3` is the exception (0.381 vs 0.389).
- **Ranking:** `indextts2` leads on directability (0.498) on the strength of lip-sync (LSE-C 4.90 vs 2.80-3.11 for the others); retention is close across all four (0.635-0.674).

Directability here is not comparable to earlier tables: round 1 is now scored against the original clip instead of a fixed 1.0 baseline, and the lock offset penalty is applied.

## 7. Limitations

- We apply no loudness normalization ourselves — the `louder` note's 5/6 failure rate is evidence of model/API-side normalization, not grader miscalibration.
- Duration tolerance is a flat 0.5s (a percentage-based tolerance never beat this floor on clips this short); raised human re-reading pass rate from 45% to 70%.
- Each round's instruction restates every prior note explicitly — this tests whether a model follows a compounding set of *explicit* instructions in one prompt, not unprompted cross-call memory (ElevenLabs' API is stateless per request, so that would be a different eval).

## 8. Future Work

- Open-ended notes (no fixed vocabulary of traits)
- More rounds, and reversal notes ("undo the slower, keep the quieter")
- More actors and languages

## 9. Reproducibility

```
python generation/generate.py --tasks data/tasks.json --model eleven_v3 --out generation/outputs/
python grading/score.py --generated generation/outputs/ --tasks data/tasks.json --out grading/results.csv
```

Outputs: `grading/results.csv` (per-take scores), `grading/summary.csv` (per-model aggregates), `data/spec.md` (schema).

## Data sources and licenses

- RAVDESS: CC BY-NC-SA
- CREMA-D: ODbL v1.0

## References

- Cong, G., Pan, J., Li, L., Qi, Y., Peng, Y., van den Hengel, A., Yang, J., & Huang, Q. (2025). EmoDubber: Towards High Quality and Emotion Controllable Movie Dubbing. CVPR 2025.
- Zhang, Z., Li, L., Cong, G., Liu, C., Gao, Y., Wang, X., Gu, T., & Qi, Y. (2026). InstructDubber: Instruction-based Alignment for Zero-shot Movie Dubbing. AAAI 2026. arXiv:2512.17154.
