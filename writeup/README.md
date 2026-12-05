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

## 4. Models

We ran four models: two commercial text-to-speech APIs and two open-source models hosted on Modal GPUs. They differ in two ways that matter for this task: **how a director's note can reach them**, and **whose voice they speak in**.

| Model | Type | How notes reach it | Voice | Sees the previous take? |
|---|---|---|---|---|
| `eleven_v3` (ElevenLabs) | Commercial TTS API | Inline audio tags, a speed setting and `...` pauses, translated from each note | One stock ElevenLabs voice for every clip | No |
| `eleven_v4` (ElevenLabs) | Commercial TTS API | Identical to `eleven_v3` | Same stock voice | No |
| `step-audio-editx` (StepFun) | Open-source audio *editor*, on Modal | Fixed edit labels (emotion, style, speed), for the newest note only | The actor's own recording, edited | Yes: each round edits the last |
| `indextts2` (bilibili IndexTTS2) | Open-source zero-shot TTS, on Modal | All notes so far as free text (`emo_text`), turned into 8 emotion scores | Cloned from the actor's original audio | No |

**`eleven_v3` and `eleven_v4`.** ElevenLabs has no free-text instruction field, so notes are translated into its controls with hand-written rules: pitch and volume become audio tags (`[lower, deeper voice]`, `[projecting loudly]`), a pause becomes `...` after the named word, and pace becomes `voice_settings.speed`. Every round sends all notes so far, and a later note replaces an earlier one it contradicts ("quieter" then "louder"). Both versions get byte-identical requests, so any difference between them is the model. The target duration cannot be sent.

**`step-audio-editx`.** Step-Audio-EditX is the closest prior work to this benchmark, run as a baseline. It edits existing audio rather than synthesizing from scratch: round 1 edits the actor's original recording, and each later round edits the previous take. A round applies only what its newest note adds, so keeping earlier notes is entirely up to the model. It accepts only fixed labels and has no pitch, volume or pause control, so notes map to the closest label: louder becomes the `loudly` style, quieter `whisper`, lower pitch `deeply`, higher pitch the `surprised` emotion (a weak proxy), and a pause re-voices the line with `...` after the word. Code is pinned to a fixed commit; it runs on an L40S.

**`indextts2`.** IndexTTS2 is zero-shot TTS: every round, it is given the actor's original recording and says the line in a copy of that voice, so, like Step-Audio-EditX (and unlike ElevenLabs' stock voice), it sounds like the person on screen. Besides the line, its only written input is `emo_text`, where we put all notes so far. It does not follow that text directly: a bundled language model first reduces it to 8 emotion scores (happy, angry, sad, afraid, disgusted, melancholic, surprised, calm), and only those scores shape the speech. Pitch, volume, pause and timing notes have no channel of their own, and only count if they shift those emotion scores. We log the scores for every take. Code and weights are pinned, generation is seeded, and it runs on an L40S.

**Literal vs. director notes.** Only `indextts2` receives the director notes themselves. ElevenLabs and Step-Audio-EditX have no free-text input, and sending a scene note as an ElevenLabs tag got it read aloud (a 2.8 s line came out as long as 12 s). So for those three models, the pipeline interprets each director note as the trait it targets ("The music in the car is blasting" becomes "Louder."), and both tracks reach them as the same controls. Their director-track scores measure whether they *execute* a note, not whether they *understand* one; only `indextts2`'s measure interpretation.

**What no model can be told.** None of the four accepts a target duration, so "fit the original timing" is never sent as a control. Lock scores measure how close each model lands on its own.

## 5. Grader

**Retention.** Each round is scored against the round immediately before it, using librosa acoustic features (pitch, energy, rate) plus a SpeechBrain ECAPA-TDNN speaker-embedding similarity, and a Whisper transcript check (`same_words`, word-error rate with contraction normalization, e.g. "it's" vs. "it is" no longer counts as a miss) that confirms the model didn't quietly rewrite the line while chasing the new note. Round 1 has no prior round to compare against, so its `retention_score` is fixed at 1.0 as a baseline, not an earned score. `duration_fit` checks the take's total length against the original clip within a tolerance.

**Pause scoring.** For notes that ask for a pause at a specific word (e.g. "pause after 'way'"), we get word-level timestamps from Whisper and then measure the actual silence level in the audio around that word's boundary, rather than just the gap between Whisper's word timestamps. On this dataset the raw inter-word gaps were near-zero on 58 of 60 takes regardless of whether a pause was requested, so timestamps alone can't tell a real pause from TTS's normal word spacing; measuring silence directly can.

**Lock.** Lip-sync is scored by muxing the generated audio onto the original video and running SyncNet to get LSE-D (distance, lower is better) and LSE-C (confidence, higher is better), plus a continuous `duration_match` against the original clip length.

**Directability score.** A single headline number, the mean of `retention_score` and a normalized lock score, `lock_norm = clip((LSE-C - 0.82) / (5.04 - 0.82), 0, 1)`. The anchors come from the reference run: 0.82 is silence's raw LSE-C, 5.04 is the average LSE-C of a take matched to its own original soundtrack.

## 6. Results

| | Retention | LSE-C | Fits-duration rate | Directability |
|---|---|---|---|---|
| Round 1 | 1.00 (baseline) | 3.31 | 40% | 0.789 (lock only) |
| Round 2 | 0.724 | 3.08 | 35% | 0.622 |
| Round 3 | 0.788 | 2.63 | 70% | 0.609 |
| Overall (rounds 2-3) | 0.756 | 3.01 | 48% | 0.616 |

Findings:
- Retention improves from round 2 to round 3 (0.724 -> 0.788) while lip-sync confidence drops (LSE-C 3.08 -> 2.63): holding onto more compounding notes costs timing fidelity to the original take.
- `same_words` stays at 0.99-1.00 across all three rounds, so retention drops reflect real acoustic/prosodic misses, not the model rewriting the line.
- Pause scoring passes 39/39: requested pauses measure 0.21-1.20s of silence, takes with no pause note measure 0.05s or less, a clean separation.

Single-model caveat: results above are `eleven_v3` only; cross-model comparison pending additional runs.

## 7. Limitations

- We don't apply any loudness normalization ourselves; the `louder` note's 5/6 failure rate is evidence the model (or ElevenLabs' API) is normalizing output loudness regardless of instruction, not evidence our grader is miscalibrated.
- `note_style` (literal vs. director) is tracked in the task data and reported as a post-hoc comparison, but the grader does not apply a different threshold for either style.
- Duration tolerance is a flat 0.5s for this dataset. We tried a percentage-based tolerance first; because every clip here is under 3.33s, a 15%-of-duration tolerance never exceeded the 0.5s floor anyway, so we simplified to the flat value. This raised the human re-reading pass rate from 45% (at 0.25s) to 70%.
- `same_words` (our WER-based transcript check) originally flagged contractions like "it's" vs. "it is" as mismatches; normalizing contractions before comparing removed a class of false positives that weren't actual script deviations.
- Round 1's `retention_score` is a fixed 1.0 baseline, not an earned score, there's no prior round to compare it against. Any "drop" from round 1 to round 2/3 should be read as a drop from a perfect baseline, not from a measured peak.
- This is a single-model result (`eleven_v3`); we have not yet compared against a second model.
- Each round's instruction explicitly restates every prior note. This eval tests whether a model can follow a compounding set of *explicit* instructions in a single prompt, not whether it can recall notes it was never given in the current call. ElevenLabs' TTS API is stateless per request, so testing unprompted cross-call memory isn't meaningful here; that would be a different eval, built on a session-based model. Audio MultiChallenge and Meeseeks test multi-turn instruction-following the same way, via explicit context, not raw recall.

## 8. Future Work

- Open-ended notes (no fixed vocabulary of traits)
- More rounds, and reversal notes ("undo the slower, keep the quieter")
- More actors and languages

## 9. Reproducibility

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

- Cong, G., Pan, J., Li, L., Qi, Y., Peng, Y., van den Hengel, A., Yang, J., & Huang, Q. (2025). EmoDubber: Towards High Quality and Emotion Controllable Movie Dubbing. CVPR 2025.
- Zhang, Z., Li, L., Cong, G., Liu, C., Gao, Y., Wang, X., Gu, T., & Qi, Y. (2026). InstructDubber: Instruction-based Alignment for Zero-shot Movie Dubbing. AAAI 2026. arXiv:2512.17154.
