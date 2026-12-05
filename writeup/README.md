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

| | Retention | LSE-C | Fits-duration rate | Directability |
|---|---|---|---|---|
| Round 1 | 1.00 (baseline) | 3.31 | 40% | 0.789 (lock only) |
| Round 2 | 0.724 | 3.08 | 35% | 0.622 |
| Round 3 | 0.788 | 2.63 | 70% | 0.609 |
| Overall (rounds 2-3) | 0.756 | 3.01 | 48% | 0.616 |

- Retention improves round 2→3 (0.724→0.788) while lip-sync confidence drops (LSE-C 3.08→2.63): holding more compounding notes costs timing fidelity.
- `same_words` holds at 0.99-1.00 across all rounds, so retention drops are real acoustic/prosodic misses, not the model rewriting the line.
- Pause scoring passes 39/39: requested pauses measure 0.21-1.20s of silence vs. ≤0.05s with no pause note, a clean separation.

*Single-model result (`eleven_v3`); cross-model comparison pending.*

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
