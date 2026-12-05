# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Frontier AI Evals Hackathon @ Cornell · Voice Track**
[Abhijit Somala, Ethan Liu, Yvonne Hao] · [https://github.com/abhisomala/evals_hackaton.git] · [Video link]

---

## TL;DR

In film, a line is rarely right on the first take. A director gives a note, listens, gives another, and expects the performance to build without losing what already worked. Our benchmark **Roll Sound, Take 3** tests whether text-to-speech models can work the same way: given three rounds of stacking notes on a real actor's clip, does the model follow each new note, keep the earlier notes, and avoid breaking anything else? Because the new voice has to play over the original footage, we also check whether it still lip-syncs to the actor on screen. Finally, we test whether models understand notes phrased the way directors actually talk on set, or only literal instructions.

**Headline:** eleven_v3 reaches a mean Directability Score of [TBD: fill from rescore] across 60 note-cases. Lip-sync stays near the unsynced-human reference (LSE-D 12.5 vs. 12.8 for silence), and the model largely ignores explicit volume notes, 5 of 6 "louder" rounds got quieter instead, most likely API-side loudness normalization overriding the direction.

---

## 1. What happens on set

On a set or in a recording booth, a director rarely gets the take they want on the first try. They give a note ("bring it down"), listen, give another ("now hold after a word"), and expect the performer to *stack* those changes without losing what already worked. Each take that ignores or undoes a note costs studio time, actor time, and money.

Voice models are increasingly used for temp tracks, game dialogue, ADR, and localization. Their value in production depends less on how good a single take sounds and more on whether they can be **directed**: take a note, apply it, and remember it. If a model can't hold three notes, a human still has to fix the take by hand, and the model hasn't saved any work.

## 2. What Exists and What's Missing

| Eval | What it tests | What it doesn't |
|---|---|---|
| VoiceCodeBench (track example) | Exact transcription of names, URLs, numbers | Speech understanding only, not performance |
| InstructTTSEval | Following natural-language style instructions in TTS | Single shot: no second take, no memory |
| Movie-dubbing evals (EmoDubber, InstructDubber, etc.) | Timing, lip-sync, and emotion against video | One script-to-dub pass, no iterative notes |
| Meeseeks, MultiChallenge | Multi-turn instruction following with feedback | Text LLMs only |

Multi-turn instruction following is a known weak point for text models, and one-shot voice control has its own benchmarks. **No eval we found tests whether a voice model holds notes across takes.** 

## 3. Task Design

### Data
20 clips from **CREMA-D** (Cao et al., 2014; Open Database License). They cover 3 actors (male 51, male 32, female 33), the 3 longest CREMA-D sentences, and 3 starting emotions (neutral, angry, sad). We hand-checked every clip for a visible face and clean audio, and kept the 20 longest (2.4–3.3 s) so there is room for a pause note. Each clip's duration is **locked**: every generated take must fit it, just as dialogue must fit a picture-locked edit.

CREMA-D has the same lines spoken by different actors in different emotions. That lets us vary the starting delivery while keeping the words fixed.

### Task
Each clip gets **3 rounds** of notes. Each round adds one new note and restates the earlier ones, like a marked-up script:

| Round | Instruction given to the model |
|---|---|
| 1 | Pitch it a bit lower. Same volume and pace. |
| 2 | Project more, like they're across the room. *Keep the lower pitch.* |
| 3 | Add a short pause after 'way'. Still finish on time. *Keep the lower pitch and the extra volume.* |

### Notes
- **3 attributes**, one per round: loudness (louder / quieter), pitch (higher / lower), pause (add a beat after a target word).
- **Balanced:** each direction appears 10×, pause 20×. The order rotates so every attribute appears about equally in every round. A drop in round 3 therefore reflects stacking, not harder notes landing there.
- **No speed notes:** with a locked duration, "slower" would conflict with fitting the clip. Timing is tested two ways: fits_original_duration (does the whole take still fit the locked runtime) and, now, the pause note itself, scored by measuring the gap after the target word via Whisper word-level timestamps against that clip's own baseline (round 1, no pause note).

### Lock: lip-sync to the original take
Every generated take is muxed onto the original, untouched video, replacing only the audio track, and scored for lip-sync against the real actor's face using SyncNet (LSE-D / LSE-C). This is the second of two scored pillars alongside Retention, and it's what makes "locked duration" more than a convenience; drift too far from the original timing and the take audibly desyncs from the footage it has to play over.

### Directed vs. prompted
Half the notes are **literal**, half **director-style** ("Project more, like they're across the room."), 30 each and 10 per round. We report follow-through rate grouped by note_style as a post-hoc analysis, the grader itself scores both the same way; any gap between them is a finding about the model, not a different scoring bar.

### Expected outcomes
Each round lists `expected_new_traits` (e.g. `louder`) and `expected_retained_traits`. The retained list always includes `same_words` and `fits_original_duration`, plus every earlier note. Every note has one measurable right answer.

**Expert check:** a second filmmaker read all 60 notes without context and wrote what each should change: [X/60] matched. **Contamination:** the clips are public, but the notes and expected traits are new, so models can't have memorized the answers.

## 4. Grader
Two pillars, scored independently per take:

**Retention** — did the take keep what earlier rounds built, and apply what this round asked for? Combines: acoustic features (librosa: pitch, RMS energy, speaking rate, pause ratio, spectral centroid) compared against the immediately preceding round; SpeechBrain ECAPA-TDNN speaker/emotion embedding similarity across all prior rounds; a Whisper+jiwer same_words check confirming the model said the scripted line at all (contractions normalized on both sides so "I am"/"I'm" don't count as errors); and duration_fit against the locked clip length, with tolerance set to the larger of 0.5s or 15% of the original duration, chosen from the real variance observed in human re-readings rather than an arbitrary number.

**Lock** — does the take still sync to the original video? The generated audio is muxed onto the untouched source clip and scored with SyncNet (LSE-D, LSE-C), plus the continuous duration_match distance.

directability_score combines both into one number: the mean of retention_score and a normalized Lock score derived from lipsync_lse_c [document exact normalization once Devin returns it].

Round 1 has no prior round to diff against, so retention_score is fixed at 1.0 as a baseline, not an earned score, any later comparison to round 1 should read it that way.


## 5. Results
AFTER:
| Round | Retention | LSE-D | LSE-C | Duration match | Same words | Fits duration |
|---|---|---|---|---|---|---|
| 1 (baseline) | 1.00 | 12.13 | 3.31 | 0.76s | 99% | 5% |
| 2 | 0.65 | 12.50 | 3.08 | 0.57s | 99% | 20% |
| 3 | 0.69 | 12.96 | 2.63 | 0.38s | 99% | 45% |
| All | 0.67 | 12.53 | 3.01 | 0.57s | 99% | 23% |

Pause notes: [TBD, fill pass rate once pause scoring lands]
Directability score: [TBD, fill once it lands]

Three findings:
1. Retention drops after round 1 and partially recovers by round 3, consistent with the model losing some earlier notes under compounding instructions but not collapsing entirely.
2. louder notes failed 5 of 6 times (median take 11% quieter), well past the 5% noise threshold, pointing to API-side loudness normalization rather than the model ignoring direction.
3. Lip-sync sits close to the unsynced-human reference baseline across all rounds, the model is speaking the right content but not naturally timed to the footage it has to play over.

[If a second model lands: add the comparison table here. If not: "Results below are for one model, eleven_v3; a second model did not land in time for this submission."]

## 6. Limitations

- **Loudness normalization:** some TTS APIs appear to normalize output volume regardless of instruction, our data shows this directly (louder failed 5/6 of the time). We do not currently have a vocal-effort measure independent of normalization, loudness results should be read with this limitation in mind.
- **Director-style notes** are scored identically to literal notes, we don't apply a looser threshold. Any difference in follow-through rate between the two styles is reported as a finding, not built into the grader.
- **Duration tolerance** was set from the real variance observed in a human re-reading reference run (55% failed the stricter 0.25s bound), not chosen arbitrarily.
- **Round 1** is structurally unmeasured, it's the baseline with nothing to retain yet, not a scored outcome.
- Only one model, eleven_v3, was scored end-to-end in time for this submission. [Remove if a second lands.]

## 7. Future Work

- Open-ended notes ("more urgent," "less rehearsed") scored by human raters.
- More rounds, plus reversal and repeat notes ("actually, back to normal volume," "still not quiet enough"), to find where memory breaks.
- More actors, languages, and real film dialogue.

## 8. Reproducibility

pip install -r requirements.txt -r grading/requirements.txt
python generation/generate.py --tasks data/tasks.json
python grading/score.py --tasks data/tasks.json --outputs-dir generation/outputs --clips-dir data/clips --results grading/results.csv --models eleven_v3

Lip-sync scoring additionally requires a SyncNet checkout and conda environment; see grading/README.md for setup. Tasks live in data/tasks.json (schema and selection process in data/spec.md). Grader details are in grading/README.md. Scores are written to grading/results.csv and grading/summary.csv.

## References

- Cao et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Transactions on Affective Computing.* https://github.com/CheyneyComputerScience/CREMA-D
- InstructTTSEval: https://arxiv.org/abs/2506.16381
- Meeseeks: https://arxiv.org/abs/2504.21625
- Audio MultiChallenge: https://arxiv.org/abs/2512.14865
- VoiceCodeBench (Vals AI), track example: https://frontieraievals.com/#tracks
- [EmoDubber / InstructDubber citations, from teammate's search]
