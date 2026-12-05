# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Abhijit Somala, Ethan Liu, Yvonne Hao**

## TL;DR

Across 9 clips, each put through two independent 3-round note sequences (literal instructions and indirect director notes), every one of 4 models loses most of its lip-sync credit once timing drift is penalized: **`indextts2`** leads overall at a directability score of **0.498**, but all four models drift **8+ frames out of sync on 37-41 of every 54 takes**.

## 1. What happens on set

A director gives an actor a note between takes: "same line, but angrier." The actor carries everything from the last take and layers the new note on top, hitting the same mark, line, and timing while holding three notes at once by round three. We test whether a TTS model can do the same.

![Pipeline: a generated take gets scored two ways, Retention against the note history, Lock against the original video's timing](../pipeline.png)
*Figure 1. Each clip runs two independent note sequences — literal and director — producing 6 takes, each scored for Retention (against the original clip) and Lock (against the original video's timing). The two scores combine into a single Directability Score.*

## 2. Related work

Prior work splits in two: dubbing/TTS evals (VoiceCodeBench, InstructTTSEval, movie-dubbing benchmarks) score a single generation against a reference, and multi-turn instruction-following evals (Meeseeks, Audio MultiChallenge) score text models holding context across turns. No existing eval combines compounding voice-direction notes with lip-sync lock against the original footage — that gap is what this benchmark targets.

## 3. Task Design

**Data.** 9 clips from CREMA-D.

**Task.** Each clip gets two independent 3-round sequences: a **literal path** (explicit acoustic instructions, e.g. "speak quieter") and a **director path** (indirect notes, e.g. "give me more restraint"). Each round restates every prior note in its own path, so the model always has the full history in front of it. This produces 6 takes per clip — 3 literal, 3 director — each scored against the clip's original, pre-instruction audio.

Timing is checked two ways: whether total duration matches the original, and whether a requested pause lands where it was asked for.

**Lock.** Every generated take is muxed onto the *original, unedited* video and scored with SyncNet — this checks whether the new audio still fits mouth movements already filmed, not whether the model can generate video.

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

**Retention** — each take scored against the clip's original audio: librosa acoustic features (pitch, energy, rate), SpeechBrain speaker-embedding similarity, and Whisper transcript WER (contraction-normalized) confirming the line wasn't rewritten while chasing the new note. Pauses are scored by measuring actual silence around the target word's boundary (raw Whisper gaps were too close to zero to use directly on this dataset).

**Lock** — the generated audio is muxed onto the original video and scored with SyncNet (LSE-D/LSE-C/timing offset), plus a continuous match against the original clip's duration. **We penalize lock for timing drift**: SyncNet's confidence score is computed at its best-matching offset, not the take's actual delivered timing, so a take that drifted out of sync could otherwise still score as if it were locked.

**Directability score** — the mean of `retention_score` and a normalized, offset-penalized lock score:

`lock_norm = clip((LSE-C - 0.82) / (5.04 - 0.82), 0, 1) × max(0, 1 - |offset| / 15)`

Anchored to silence's raw LSE-C (0.82) and a take matched to its own original soundtrack (5.04); credit drops to zero once a take drifts 15+ frames (~0.6s) off the original timing.

## 6. Results

**Directability score, final:**

- **`indextts2` — 0.498** — highest overall, **37/54** takes drifted 8+ frames
- **`step-audio-editx` — 0.419** — **38/54** takes drifted
- **`eleven_v4` — 0.396** — **40/54** takes drifted
- **`eleven_v3` — 0.385** — **41/54** takes drifted

**By path** (54 takes per model, 27 per path; means over all three rounds, per-round numbers in `grading/summary.csv`):

| Model | Path | Retention | Directability | LSE-C |
|---|---|---|---|---|
| `indextts2` | literal | 0.665 | 0.479 | 5.09 |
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

Across all four models, **156 of 216 takes** (72%) are 8+ frames off the original timing.

**Findings:**
- **Lip-sync drift, not retention, is the main failure mode.** 37-41 of every 54 takes (69-76%) land 8+ frames off the original timing once notes compound, across all four models and both note styles.
- **Retention and word accuracy stay solid and nearly flat** regardless of model (retention ~0.63-0.67, same_words ~0.98-1.00): every model keeps the voice and the line right, they just drift out of sync with the footage underneath it.
- **`indextts2`'s lead comes almost entirely from lip-sync confidence**, not retention — its LSE-C (4.90) is nearly double every other model's (2.8-3.1), consistent with it being the only model cloning the actual on-screen voice fresh each round rather than editing or using a stock voice.

Directability here is not comparable to earlier tables: round 1 is now scored against the original clip instead of a fixed 1.0 baseline, and the lock offset penalty is applied.

## 7. Limitations

- Directability scores above use a lock formula that penalizes timing drift at the original best-match offset; an earlier, uncorrected version of this grader did not apply that penalty and reported notably higher (overstated) directability scores for the same takes.
- Duration tolerance is a flat 0.5s (a percentage-based tolerance never beat this floor on clips this short); raised human re-reading pass rate from 45% to 70%.
- Each round's instruction restates every prior note explicitly — this tests whether a model follows a compounding set of *explicit* instructions in one prompt, not unprompted cross-call memory (ElevenLabs' API is stateless per request, so that would be a different eval).

## 8. Future Work

- Open-ended notes (no fixed vocabulary of traits)
- More rounds, and reversal notes ("undo the slower, keep the quieter")
- More actors and languages

## 9. Reproducibility

```
python generation/generate.py --tasks data/tasks.json --model eleven_v3 --out generation/outputs/
python grading/score.py --generated generation/outputs/ --tasks data/tasks.json --out grading/results_eleven_v3.csv
```

Run once per model (`eleven_v3`, `eleven_v4`, `step-audio-editx`, `indextts2`). Outputs: `grading/results_<model>.csv` (per-take scores), `grading/summary.csv` (per-model, per-path aggregates), `data/spec.md` (schema).

## Data sources and licenses

- RAVDESS: CC BY-NC-SA
- CREMA-D: ODbL v1.0

## References

- Cong, G., Pan, J., Li, L., Qi, Y., Peng, Y., van den Hengel, A., Yang, J., & Huang, Q. (2025). EmoDubber: Towards High Quality and Emotion Controllable Movie Dubbing. CVPR 2025.
- Zhang, Z., Li, L., Cong, G., Liu, C., Gao, Y., Wang, X., Gu, T., & Qi, Y. (2026). InstructDubber: Instruction-based Alignment for Zero-shot Movie Dubbing. AAAI 2026. arXiv:2512.17154.
