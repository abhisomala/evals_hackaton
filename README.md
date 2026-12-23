# Roll Sound, Take 3

**A multi-take benchmark for AI voice directability**

*Evals Hackathon · December 2026 · Audio / video model evaluation*

Abhijit Somala, Ethan Liu, Yvonne Hao

[Full research writeup](writeup/README.md) · [Generation](generation/README.md) · [Grading](grading/README.md) · [Results](grading/summary.csv)

Most voice-generation evaluations assess a single output. This project asks a more production-oriented question: can an AI voice incorporate successive directing notes while preserving the timing of the original footage?

![Multi-take benchmark pipeline: each source clip branches into two note sequences, with three takes per sequence scored on instruction retention and synchronization.](pipeline.png)

## Findings

The reported experiment evaluates four models on nine CREMA-D clips, with two three-round note sequences per clip: 54 takes per model, 216 takes altogether.

| Model | Directability | Takes drifting 8+ frames |
| --- | ---: | ---: |
| IndexTTS2 | 0.498 | 37/54 |
| Step-Audio-EditX | 0.419 | 38/54 |
| Eleven v4 | 0.396 | 40/54 |
| Eleven v3 | 0.385 | 41/54 |

![Comparison of takes drifting eight or more frames: IndexTTS2 37, Step-Audio-EditX 38, Eleven v4 40, Eleven v3 41, out of 54 per model.](docs/synchronization-drift.svg)

**156 of 216 takes drifted at least eight frames.** In this experiment, synchronization was a major failure mode even when instruction retention remained relatively stable.

These are results on the reported clips, models and grading configuration, not a general ranking of voice models. Model input interfaces differ; see the writeup for the note translation, timing penalty and limitations.

## Method

1. Start from a fixed video and its original speech.
2. Apply successive literal or director-style instructions.
3. Measure retention using acoustic features, speaker similarity and transcription.
4. Score synchronization against the unedited video, penalizing delivered timing drift.
5. Combine retention and synchronization into the Directability Score.

## Repository

| Path | Purpose |
| --- | --- |
| [data/](data/) | Task definitions and source data documentation |
| [generation/](generation/) | Model-specific generation and configuration |
| [grading/](grading/) | Scoring, reference preparation and result tables |
| [writeup/](writeup/) | Methodology, results and limitations |

## Reproducing the experiment

Consult the [generation guide](generation/README.md) and [grading guide](grading/README.md) for model-specific prerequisites. Some model runs require commercial API access or remote compute; the commands below are examples from the existing project, not a cost-free setup.

```bash
python generation/generate.py --tasks data/tasks.json --model eleven_v3 --out generation/outputs/
python grading/score.py --generated generation/outputs/ --tasks data/tasks.json --out grading/results_eleven_v3.csv
```

Repeat with the supported model configurations. The published results are in [grading/](grading/).

## Data sources

- CREMA-D (ODbL v1.0)
- RAVDESS (CC BY-NC-SA)

Check the applicable dataset and model terms before reuse.
