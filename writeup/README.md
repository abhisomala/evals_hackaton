# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Abhijit Somala, Ethan Liu, Yvonne Hao**

## TL;DR

Across 9 clips, each run through two independent 3-round note sequences (literal and director-style), all 4 models lose most of their lip-sync credit once timing drift is penalized. `indextts2` leads at directability 0.498, but every model drifts 8+ frames out of sync on 37-41 of every 54 takes.

![Pipeline](https://raw.githubusercontent.com/abhisomala/evals_hackaton/main/pipeline.png)
*Each clip runs two note sequences, literal and director, producing 6 takes, each scored for Retention (vs. the original clip) and Lock (vs. the original video's timing), combined into one Directability Score.*

## 1. The problem

A director gives a note between takes. The actor carries everything from the last take and layers the new note on top, still hitting the same line and timing three notes deep. We test whether a TTS model can do the same.

No existing eval combines compounding voice-direction with lip-sync lock against original footage. Dubbing/TTS evals (VoiceCodeBench, InstructTTSEval) score one pass against a reference. Multi-turn evals (Meeseeks, Audio MultiChallenge) test holding context, but on text, not synced video.

## 2. Task Design

9 clips from CREMA-D. Each gets two independent 3-round note sequences: **literal** (explicit instructions) and **director** (indirect notes). This produces 6 takes per clip (3 + 3), each scored against the clip's original pre-instruction audio. Timing is checked against original duration and requested pause placement. Every take is muxed onto the *original, unedited* video and scored for lip-sync with SyncNet.

## 3. Models

| Model | Type | Notes reach it via | Voice | Sees prior take? |
|---|---|---|---|---|
| `eleven_v3` | Commercial API | Hand-translated audio tags/speed/pauses | Stock | No |
| `eleven_v4` | Commercial API | Identical to v3 | Stock | No |
| `step-audio-editx` | Open-source editor | Fixed edit labels, newest note only | Actor's own, edited | Yes |
| `indextts2` | Open-source zero-shot | Free text → 8 emotion scores | Cloned from actor | No |

Only `indextts2` receives notes as free text. The other three get each note pre-interpreted into its target trait, since a raw tag got read aloud. No model accepts a target duration.

## 4. Grader

- **Retention**: librosa acoustic features, SpeechBrain speaker-embedding similarity, and Whisper WER vs. the original clip.
- **Lock**: SyncNet LSE-D/LSE-C on audio muxed onto the original video, **penalized for timing drift** (SyncNet scores at its best-matching offset, not delivered timing, so an out-of-sync take could otherwise still score as locked).
- **Directability**: `mean(retention_score, lock_norm)`, where `lock_norm = clip((LSE-C - 0.82)/(5.04 - 0.82), 0, 1) × max(0, 1 - |offset|/15)`, zero credit at 15+ frames (~0.6s) of drift.

## 5. Results

**Directability (final):**
- `indextts2`: **0.498** (37/54 takes drifted 8+ frames)
- `step-audio-editx`: **0.419** (38/54)
- `eleven_v4`: **0.396** (40/54)
- `eleven_v3`: **0.385** (41/54)

**By path** (54 takes per model, 27 per path, mean over all 3 rounds):

| Model | Path | Retention | LSE-C | Directability |
|---|---|---|---|---|
| `indextts2` | literal | 0.665 | 5.09 | 0.479 |
| `indextts2` | director | 0.683 | 4.71 | 0.516 |
| `indextts2` | **all** | **0.674** | **4.90** | **0.498** |
| `step-audio-editx` | literal | 0.643 | 3.23 | 0.390 |
| `step-audio-editx` | director | 0.679 | 3.00 | 0.447 |
| `step-audio-editx` | **all** | **0.661** | **3.11** | **0.419** |
| `eleven_v4` | literal | 0.634 | 2.83 | 0.392 |
| `eleven_v4` | director | 0.653 | 2.78 | 0.399 |
| `eleven_v4` | **all** | **0.643** | **2.80** | **0.396** |
| `eleven_v3` | literal | 0.638 | 2.92 | 0.389 |
| `eleven_v3` | director | 0.632 | 2.94 | 0.381 |
| `eleven_v3` | **all** | **0.635** | **2.93** | **0.385** |

Across all four models, **156 of 216 takes (72%)** drift 8+ frames once notes compound.

**Findings:**
- **Lip-sync drift, not retention, is the main failure mode.** Retention stays flat (~0.63-0.67) and nearly identical across models. The gap between them is almost entirely lock.
- `indextts2`'s lead comes from lip-sync confidence (LSE-C 4.90 vs. 2.8-3.1 for the rest), consistent with it being the only model cloning the actual on-screen voice fresh each round.
- Literal vs. director notes land within a few points of each other for every model. No model handles one style meaningfully better than the other.

## 6. Limitations

- Directability uses a lock formula penalized for timing drift. An earlier, uncorrected version without that penalty reported notably higher (overstated) scores for the same takes.
- Each round restates every prior note explicitly. This tests following a compounding set of *explicit* instructions in one prompt, not unprompted cross-call memory (ElevenLabs' API is stateless per request).

## 7. Future Work

- **Open-ended notes**: no fixed vocabulary of traits, so a director could give any instruction, not just one mapped to a preset list.
- **Reversal notes**: test whether a model can undo an earlier note ("undo the slower, keep the quieter") instead of only adding new ones.
- **More actors and languages**: check whether the drift pattern found here holds outside this dataset's 9 clips.

## References

- Cong et al. (2025). EmoDubber: Towards High Quality and Emotion Controllable Movie Dubbing. CVPR 2025.
- Zhang et al. (2026). InstructDubber: Instruction-based Alignment for Zero-shot Movie Dubbing. AAAI 2026. arXiv:2512.17154.
