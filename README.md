# Roll Sound, Take 3: A Multi-Take Benchmark for AI Voices

**Abhijit Somala, Ethan Liu, Yvonne Hao**

![Pipeline: a clip branches into literal and director-style compounding notes, each generates 3 takes, and every take is scored for Retention against the original clip and Lock against the original video](pipeline.png)
*Figure 1. Each take is scored on whether it kept the instructed trait (Retention) and whether it still syncs to the original, unedited footage (Lock). The two combine into a single Directability Score.*

## The problem

On a real set, a director doesn't get the take they want in one pass. They give a note, the actor does it again, and that note has to be held while a new one gets layered on top — three notes deep, the actor is still hitting the same line, the same timing, the same face on screen. ADR (post-production dialogue replacement) works the same way: a sound editor gives rounds of notes on a dub, and the final take still has to sync to video that was locked months earlier.

No voice-AI benchmark tests this. Existing dubbing evals (EmoDubber, InstructDubber, FunCineForge, TA-Dubbing, VOX-DUB, EdiDub) grade a single pass: script in, dub out, matched to video once. Existing multi-round revision evals (Step-Audio-EditX, DialInstruct-TTS, SpeechEditBench, Audio MultiChallenge) test whether a model can hold compounding instructions, but only on audio — there's no video, no lock to break. Nobody has put a persistent video lock inside a multi-round compounding loop, even though that's the literal structure of how ADR actually gets delivered in production (e.g. sync.so's own multi-round QC pipeline: visual dubbing pass, near-final, final delivery).

## Why it matters

If a studio wants to put AI dubbing into a real pipeline, "sounds right once" isn't the bar — the take has to survive notes. A model that nails round 1 and quietly drifts out of lip-sync, or drops an earlier instruction, by round 3 is not production-ready, even if any single round looks fine in isolation. This benchmark is built to catch exactly that failure mode, which single-pass evals structurally cannot see.

## What we test

CREMA-D clips carried through rounds of compounding director notes, each take scored on whether it kept every prior instruction (Retention) and whether it still locks to the original, unedited footage (Lock). Full task design, grader methodology, and results are in [writeup/README.md](writeup/README.md).

## Reproducibility

python generation/generate.py --tasks data/tasks.json --model eleven_v3 --out generation/outputs/
python grading/score.py --generated generation/outputs/ --tasks data/tasks.json --out grading/results_eleven_v3.csv

Run once per model. Outputs: `grading/results_<model>.csv`, `grading/summary.csv`, `data/spec.md`.

## Data sources
- RAVDESS (CC BY-NC-SA)
- CREMA-D (ODbL v1.0)
