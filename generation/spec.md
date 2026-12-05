# Spec — Person B: Generation Pipeline

## Goal
For every clip in `data/tasks.json`, generate 3 rounds of dubbed audio via ElevenLabs v3,
where each round's generation is conditioned on the compounding instruction history, not
just the latest instruction in isolation.

## Inputs
- `data/tasks.json` (clip_id, rounds[], each round has an `instruction` string)
- ElevenLabs API key + Creator plan access (already confirmed available)

## Build this
`generation/generate.py` with roughly this shape:

```python
def generate_round(clip_id: str, round_num: int, instruction: str,
                    prior_instructions: list[str], prior_audio_path: str | None) -> str:
    """
    Calls ElevenLabs v3 to generate audio for this round.
    Must pass prior_instructions (compounding context) and, if the API supports it,
    prior_audio_path as a reference so the model can build on the previous take
    rather than generating blind.
    Returns the path to the written wav file.
    """

def run_all_tasks(tasks_json_path: str, output_dir: str, model_ids: list[str]) -> None:
    """
    Loads tasks.json, iterates every model_id, every clip, every round in order,
    calls generate_round per round per model, writes outputs, logs what was sent.
    """
```

Use ElevenLabs eleven_v3's audio tags / voice_settings for directed emotional control
(e.g. tags for anger, pacing, quietness) — don't just stuff adjectives into the text prompt
if the API has a structured control path.

## Models — test at least two, this is required
Run the full task set through at least two ElevenLabs model_ids:
- `eleven_v3` (directed audio-tag control)
- `eleven_multilingual_v2` or `eleven_turbo_v2_5` (no audio-tag support, weaker instruction-following)

Parameterize model_id as a loop variable, don't hardcode one model. This is required by the
hackathon rubric's "results that separate models" criterion, not optional polish.

## Output contract — exact, do not deviate
- `generation/outputs/<model_id>/<clip_id>/round_<n>.wav` for n in 1,2,3
- `generation/outputs/<model_id>/<clip_id>/generation_log.json` — what instruction text + prior
  context was actually sent for each round, for debugging drift later. Shape:
  ```json
  [{"round": 1, "instruction": "...", "prior_instructions": [], "api_params": {...}}]
  ```

## Acceptance criteria
- [ ] At least 2 model_ids tested, each producing a full set of outputs
- [ ] Every clip_id in tasks.json has exactly 3 wav files in its output folder, per model_id
- [ ] Round 2 and round 3 calls demonstrably include round 1 (and round 2) context,
      not just the current round's instruction alone — visible in generation_log.json
- [ ] Script runs end-to-end with one command: `python generation/generate.py`
- [ ] No hardcoded clip_ids — reads everything from tasks.json so A's real data drops in cleanly

## Do not touch
data/, grading/, writeup/ (read data/tasks.json, never write to it)
