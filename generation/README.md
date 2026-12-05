# Person B — Generation pipeline

Owns everything in this folder. Do not touch /data or /grading. Full spec: [spec.md](spec.md).

## Run

```bash
python generation/generate.py                      # all Tier 1 models, every clip in data/tasks.json
python generation/generate.py --dry-run            # print exactly what would be sent; no API calls
python generation/generate.py --models eleven_v3 --clips ravdess_01     # one model, one clip
python generation/generate.py --force              # redo clips that are already complete
```

API keys come from the environment or a repo-root `.env` (gitignored):
`ELEVENLABS_API_KEY`, `OPENAI_API_KEY`.
Optional voice overrides: `ELEVENLABS_VOICE_ID`, `OPENAI_TTS_VOICE`.
One voice per model is used for every clip and round.

Before any API call the script checks that every clip has a spoken line, every ElevenLabs
note maps to a control, and every selected model has a key. Complete clips are skipped on
rerun. A failing clip is reported at the end without stopping the other models.

## Output contract — exact, don't deviate

```
outputs/<model_id>/<clip_id>/round_<n>.wav
outputs/<model_id>/<clip_id>/generation_log.json
```

model_ids: `eleven_v3`, `gpt-4o-mini-tts` (Hume Octave dropped: no credits). Person C's scorer reads this
pattern. WAVs are 16-bit mono; the sample rate is whatever the vendor returns (24 kHz for
ElevenLabs and OpenAI).

`generation_log.json` has one entry per round with the spec's keys (`round`, `instruction`,
`prior_instructions`, `api_params`) plus `model_id`, `line`, `prior_audio` (whether and how
the previous take was sent), `output`, `duration_sec` and `target_duration_sec`.

## How each model gets the note history

| model_id | Direction sent | Previous take sent? |
|---|---|---|
| `eleven_v3` | All notes so far, mapped to inline audio tags (`[angry] [quietly] …`) and `voice_settings.speed` for pace | No, the API takes no reference audio |
| `gpt-4o-mini-tts` | All notes so far plus the target duration, in `instructions` | No, the API takes no reference audio |

ElevenLabs has no free-text instruction field, so its notes go through
`ELEVENLABS_TAG_LEXICON` / `ELEVENLABS_PACE_LEXICON` in `generate.py`. A note matching neither stops the run, so extend them when real notes land.
ElevenLabs also can't be told the target duration.

## The spoken line

`tasks.json` has no transcript field. The script decodes the line from RAVDESS/CREMA-D
source filenames (both datasets use fixed sentences), or reads it from `lines.json`
(clip_id → text). `lines.json` currently holds placeholders for the two placeholder clips.

## Known caveats

- OpenAI lists `gpt-4o-mini-tts` as deprecated, shutting down on January 6, 2027.
