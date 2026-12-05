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

## Models — final tiered plan, do not keep revising this
Tier 1 — build and prove the pipeline on these first, native APIs, all directly instructable:
- `eleven_v3` (ElevenLabs, inline audio tags + voice_settings)
- `gpt-4o-mini-tts` (OpenAI, `instructions` param: accent, emotion, pace, tone)
- ~~Hume Octave~~ — dropped 2026-12-05: no Hume credits. Tier 1 is now the two models above,
  which still meets the "at least 2 model_ids" criterion.

Tier 2 — add only once Tier 1 runs clean end to end, same effort level as Tier 1:
- Google Gemini TTS (style prompts in plain English; direct API or via Vercel AI Gateway, either is fine)
  → built as `gemini-tts`, through Vercel AI Gateway (`google/gemini-3.8-flash-tts`).

Tier 3 — exactly ONE stretch slot, highest narrative payoff, run on Modal's GPU credit (not
locally, avoid CUDA/driver setup risk on a laptop):
- Step-Audio-EditX — this is the paper already cited as closest prior work in the novelty
  argument. Running it through the actual task and showing it fails the video-lock constraint
  turns a citation into a demonstrated result. Do NOT also attempt IndexTTS2, CosyVoice, or
  Parler-TTS — one open-source model is the ceiling given time left, and this is the
  highest-value one. If Step-Audio-EditX setup stalls on Modal after a reasonable number of
  tries, drop Tier 3 entirely rather than burning the rest of the session on it.
  → built as `step-audio-editx` (`generation/modal_step_audio.py` + backend in `generate.py`).
- Update: Step-Audio-EditX ran clean on all 20 clips, so the "one model" ceiling was lifted and
  IndexTTS2 was added as a second Tier 3 model: built as `indextts2`
  (`generation/modal_indextts2.py` + backend in `generate.py`). Zero-shot TTS in the actor's
  own voice, directed only through emotion text; see generation/README.md.

If using Vercel AI Gateway for any model: test with ONE throwaway call first whether its generic
generateSpeech() actually passes through vendor-specific instruction/tag parameters, or silently
strips them to plain text+voice. A stripped model is not a fair comparison, flag it immediately.

Parameterize model_id (and which API each one calls) as a loop/config, don't hardcode one model.
This whole multi-model requirement is the hackathon rubric's "results that separate models"
criterion, not optional polish.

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
