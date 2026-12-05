# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Frontier AI Evals Hackathon @ Cornell · Voice Track**
[Abhijit Somala, Ethan Liu, Yvonne Hao] · [https://github.com/abhisomala/evals_hackaton.git] · [Video link]

---

## TL;DR

In film, a line is rarely right on the first take. A director gives a note, listens, gives another, and expects the performance to build without losing what already worked. Our benchmark **Roll Sound, Take 3** tests whether text-to-speech models can work the same way: given three rounds of stacking notes on a real actor's clip, does the model follow each new note, keep the earlier notes, and avoid breaking anything else? Because the new voice has to play over the original footage, we also check whether it still lip-syncs to the actor on screen. Finally, we test whether models understand notes phrased the way directors actually talk on set, or only literal instructions.

**Headline:** [Best model] reaches a Directability Score of [X%], vs. [Y%] for a human [if baseline recorded]. [One-line key finding, e.g. "Every model's score drops from round 1 to round 3, mostly because they forget earlier notes," or "Director-style notes are followed [N]× less often than literal ones."]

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
- **No speed notes:** with a locked duration, "slower" would conflict with fitting the clip. Timing is tested through the pause note instead.

### Directed vs. prompted
Half the notes are **literal** ("Louder, please. Same pace and tone.") and half are **director-style** ("Project more, like they're across the room."), 30 each and 10 per round. Both target the same measurable change, so any gap between them reflects how the note is phrased.

### Expected outcomes
Each round lists `expected_new_traits` (e.g. `louder`) and `expected_retained_traits`. The retained list always includes `same_words` and `fits_original_duration`, plus every earlier note. Every note has one measurable right answer.

**Expert check:** a second filmmaker read all 60 notes without context and wrote what each should change: [X/60] matched. **Contamination:** the clips are public, but the notes and expected traits are new, so models can't have memorized the answers.

## 4. Grader




## 5. Results



## 6. Limitations

- **Pilot scale:** 20 clips × 3 rounds = 60 note-cases per model; 3 actors, 3 sentences.
- **Short, low-res clips** (2.4–3.3 s, 480×360) and read, emotion-labeled sentences rather than real film dialogue.
- **Loudness normalization:** some TTS APIs normalize output volume. We add a vocal-effort measure to compensate, but loudness results should be read with this in mind. [Note if observed.]
- **Director-style notes** can legitimately shift tone ("like someone's sleeping in the next room"), so collateral damage is judged more loosely for that style.
- **Measurable notes only:** we test notes with a clear acoustic target. Open-ended direction ("more urgent," "warmer") isn't covered.

## 7. Future Work

- Open-ended notes ("more urgent," "less rehearsed") scored by human raters.
- More rounds, plus reversal and repeat notes ("actually, back to normal volume," "still not quiet enough"), to find where memory breaks.
- Lip-sync scoring (SyncNet) against the locked video.
- More actors, languages, and real film dialogue.

## 8. Reproducibility

```bash
pip install -r requirements.txt
python [run.py] --tasks data/tasks.json --models [models]
```

Tasks live in `data/tasks.json` (see `data/README.md` for the schema and selection process). Grader details are in `grading/README.md`. Raw scores, figures, and example audio for each failure type are in `results/`. To add clips or notes, add entries to `tasks.json` following the same schema. [Note how it maps to the hackathon template.]

## References

- Cao et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Transactions on Affective Computing.* https://github.com/CheyneyComputerScience/CREMA-D
- InstructTTSEval: https://arxiv.org/abs/2506.16381
- Meeseeks: https://arxiv.org/abs/2504.21625
- Audio MultiChallenge: https://arxiv.org/abs/2512.14865
- VoiceCodeBench (Vals AI), track example: https://frontieraievals.com/#tracks
- [EmoDubber / InstructDubber citations, from teammate's search]
