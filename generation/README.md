# Person B — Generation pipeline

Owns everything in this folder. Do not touch /data or /grading. Full spec: [spec.md](spec.md).

## Run

```bash
python generation/generate.py                      # all Tier 1 models, every clip in data/tasks.json
python generation/generate.py --dry-run            # print exactly what would be sent; no API calls
python generation/generate.py --models eleven_v3 --clips cremad_01      # one model, one clip
python generation/generate.py --force              # redo clips that are already complete
python generation/generate.py --models eleven_v4    # Tier 2: Eleven v4
python generation/generate.py --models eleven_v3 gpt-4o-mini-tts gemini-tts   # add Tier 2 Gemini
python generation/generate.py --models step-audio-editx                      # Tier 3, on Modal
python generation/generate.py --models indextts2                             # Tier 3, on Modal
```

(Use `python3` if your machine has no `python` command.)

API keys come from the environment or a repo-root `.env` (gitignored):
`ELEVENLABS_API_KEY`, `OPENAI_API_KEY`, and `AI_GATEWAY_API_KEY` (Vercel AI Gateway) for `gemini-tts`.
`step-audio-editx` and `indextts2` use your Modal login instead (`pip3 install modal`,
`python3 -m modal setup`) and need their app deployed once:
`python3 -m modal deploy generation/modal_step_audio.py` / `generation/modal_indextts2.py`.
Optional overrides: `ELEVENLABS_VOICE_ID`, `OPENAI_TTS_VOICE`, `GEMINI_TTS_VOICE`
(default `Kore`), `GEMINI_TTS_MODEL` (default `google/gemini-3.8-flash-tts`).
One voice per model is used for every clip and round.

Before any API call the script checks that every clip has a spoken line, every ElevenLabs
note maps to a control, and every selected model has a key. On rerun, a clip is skipped
only if its log shows the same notes, line and target duration as the current `tasks.json`
and the exact requests that would be sent now; a changed voice, note mapping or request
setting regenerates it. Takes are built in `outputs/.staging/` and swapped in as a whole
folder once every round succeeds, so a failed or interrupted run (even with `--force`)
never destroys a complete set or leaves old and new takes mixed. A failing clip is reported at the end without
stopping the other models. Requests are retried only when they never reached the server
(connection errors) or got 429/5xx, so a take isn't billed twice.

## Output contract — exact, don't deviate

```
outputs/<model_id>/<clip_id>/round_<n>.wav
outputs/<model_id>/<clip_id>/generation_log.json
```

model_ids: `eleven_v3`, `gpt-4o-mini-tts` (Tier 1; Hume Octave dropped: no credits),
`eleven_v4` (Tier 2, same key and controls as v3), `gemini-tts` (Tier 2, through Vercel
AI Gateway), and `step-audio-editx` and `indextts2` (Tier 3, on Modal). Person C's scorer reads this
pattern. WAVs are 16-bit mono; the sample rate is whatever the vendor returns (24 kHz for
ElevenLabs and OpenAI).

`generation_log.json` has one entry per round with the spec's keys (`round`, `instruction`,
`prior_instructions`, `api_params`) plus `model_id`, `line`, `prior_audio` (whether and how
the previous take was sent), `output`, `duration_sec` and `target_duration_sec`, plus `response` when the model
reports something back (IndexTTS2's emotion scores).

## How each model gets the note history

| model_id | Direction sent | Previous take sent? |
|---|---|---|
| `eleven_v3` | All notes so far, mapped to inline audio tags (`[lower, deeper voice] [projecting loudly] …`), `...` after a word for a pause, and `voice_settings.speed` for pace | No, the API takes no reference audio |
| `eleven_v4` | Same as `eleven_v3` (same tags, pauses and speed), so the comparison isolates the model | No, the API takes no reference audio |
| `gpt-4o-mini-tts` | All notes so far plus the target duration, in `instructions` | No, the API takes no reference audio |
| `gemini-tts` | Same text as `gpt-4o-mini-tts`, in the gateway's `instructions` field | No, the gateway speech endpoint takes no reference audio |
| `step-audio-editx` | Only what the newest note adds, as fixed edit labels (see below) | Yes: it edits the previous take; round 1 edits the actor's original audio |
| `indextts2` | All notes so far as `emo_text`, which the model turns into 8 emotion scores | No; every round is voiced from the actor's original audio (voice reference) |

`gemini-tts` calls Gemini through Vercel AI Gateway's speech endpoint, not Google directly.
The gateway reports options it didn't apply as `warnings` instead of failing, so any
warning fails that clip: a stripped `instructions` would otherwise produce an undirected
take. Make one real call (`--models gemini-tts --clips cremad_01`) and listen before the
full run, to check the directions are followed and not read aloud.

`step-audio-editx` runs Step-Audio-EditX (StepFun, pinned commit) on a Modal GPU via
`modal_step_audio.py`. It is an audio *editor*, not TTS: round 1 edits the actor's original
audio (extracted from the clip's `source_file`), each later round edits the previous take,
and a round applies only what its note adds ("keep …" needs no edit, so retention is
entirely the model's doing; a keep-only round passes the take through unedited, and a note
whose new traits have no label fails that clip only). It only accepts fixed labels and has no pitch, volume or pause
control, so notes map to the closest label (`STEP_AUDIO_TAG_LABELS` in `generate.py`):
louder → style `loudly`, quieter → style `whisper`, lower pitch → style `deeply`, higher
pitch → emotion `surprised` (weak), and a pause re-voices the line with `...` after the
word in the same voice (`clone`), which may not preserve earlier edits. Say this in the
writeup alongside the ElevenLabs translation caveat.

`indextts2` runs IndexTTS2 (bilibili, pinned code commit and weights revision) on a Modal GPU
via `modal_indextts2.py`. It is zero-shot TTS: every round speaks the line in the voice of the
actor's original audio (from the clip's `source_file`), so it is the only model that sounds
like the actor on screen. Its one free-text channel is `emo_text`, which a bundled Qwen model
turns into 8 emotion scores (happy, angry, sad, afraid, disgusted, melancholic, surprised,
calm), scaled by `emo_alpha` 0.6 (the repo's recommendation for text-driven emotion). All
notes so far are sent as-is; the scores they produced are logged in each round's `response`.
There is no pitch, volume, pause or duration control (the paper's duration control isn't in
the v2 release), so those notes count only if the emotion scores happen to carry them. Say
this in the writeup. Generation is seeded (`seed` 0) so reruns are repeatable.

## Note tracks

`tasks.json` has two versions of each clip: `_literal` (plain notes: "Lower your pitch.") and
`_director` (scene notes the model must interpret: "The music in the car is blasting.").
Each round's `instruction` there holds every note so far; the pipeline uses `note_only` (the
newest note) and keeps the history itself, so no note is sent twice.

- Free-text models (`gpt-4o-mini-tts`, `gemini-tts`, `indextts2`) get both tracks the same way.
- `eleven_v3` / `eleven_v4` and `step-audio-editx` have no free-text input, so on director
  clips **the pipeline does the interpreting**: each round's expected trait
  (`expected_new_traits`) becomes a plain note (`DIRECTOR_TRAIT_NOTES`: "Louder.",
  "Pause after 'stop'.", …) that goes through the same lexicons as the literal track. The
  scene note is still logged as `instruction`; what it was turned into is in
  `api_params.director_notes_interpreted_as`. Their director scores therefore measure
  execution, not interpretation; say so in the writeup. (Sending the scene notes as
  free-form v3 tags was tried: ElevenLabs read them aloud.)

ElevenLabs has no free-text instruction field, so its literal notes are translated by the
lexicons in `generate.py`, applied in order:

- Pitch → `[higher pitch]` / `[lower, deeper voice]` (v3 has no pitch setting; its docs
  recommend descriptive tags). Volume → `[projecting loudly]` / `[quietly]`.
- "Pause after 'way'" / "hold after 'think'" → `...` inserted after that word in the line
  (logged as `api_params.pauses_after`). Preflight checks the word is in the clip's script.
- A negated mention ("less angry", "don't shout", "don't slow down") removes that tag or
  pause, or cancels only that pace change. A word that is part of an instruction ("drop" in
  "drop the pitch") never counts as negation.
- A later tag replaces earlier ones it contradicts (`TAG_CONFLICTS`, e.g. "quieter" then
  "louder"); dropped tags are logged in `api_params.tags_dropped_by_later_notes`.
- "Same volume and pace" / "still finish on time" ask for no change and add nothing.

A note matching no lexicon, or one that only cancels something no earlier note asked for
("less loud" as the first note), stops the run, so extend the lexicons if new kinds of
note land.
ElevenLabs also can't be told the target duration.

## The spoken line

Read from each task's `script` field in `data/tasks.json`. A clip with a missing or empty
`script` stops the run during preflight.

## Known caveats

- OpenAI lists `gpt-4o-mini-tts` as deprecated, shutting down on January 6, 2027.
