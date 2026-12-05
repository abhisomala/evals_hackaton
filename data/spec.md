# Spec — Person A: Data & Task Design

## Goal
Produce a finalized `tasks.json` and the matching source clips so Generation and Grading
can run against real data instead of placeholders.

## Inputs
- RAVDESS dataset (download via Zenodo, CC BY-NC-SA license)
- CREMA-D dataset (more permissive, ODbL v1.0 license)

## Steps
1. Download 5-8 clips total across both datasets. Selection criteria:
   - Clear frontal face visible for the whole clip (lip-sync scoring needs this)
   - Clean audio, no background noise/music
   - Clip length 2-5 seconds (short enough to iterate fast, long enough to have real prosody)
2. Save clips to `data/clips/<clip_id>.mp4` (video required, not audio-only — Lock scoring needs video)
3. For each clip, write exactly 3 rounds of director notes. Hard requirements per round:
   - Round 1: a single clear instruction (e.g. emotional tone, pace)
   - Round 2: a NEW instruction that must coexist with round 1's trait (not replace it)
   - Round 3: a third instruction that must coexist with both prior traits
   - Each round must be checkable: write `expected_retained_traits` and `expected_new_traits`
     as short tags (e.g. "anger", "quiet", "slower_pace") that Grading can map to measurable
     acoustic/embedding signals. Don't write vague instructions like "make it better."
4. Fill in `original_duration_sec` per clip by measuring the actual video file
   (`ffprobe -v error -show_entries format=duration -of csv=p=0 <file>`).
5. Update `data/tasks.json` replacing the 2 placeholder entries with the real finalized set.
   Schema must not change — same keys, same structure, only values change.

## Two-path design (current tasks.json)
Every source clip appears twice, as two independent 3-round compounding note sequences:
- `<clip>_literal` — explicit acoustic notes ("Speak quieter." -> "Lower your pitch." -> "Add a short pause after 'stop'").
- `<clip>_director` — indirect scene notes aimed at the same traits ("The baby finally fell asleep in the back seat." -> ...).
Both paths of a clip target the same trait in the same round, so they differ only in how the note is phrased.
Each round's `instruction` restates every earlier note of its own path; `note_only` is the newest note alone.
The path is each round's `note_style` (`literal` | `director`, same for all 3 rounds of a task); graders may also
read an optional task-level `track`. The shared source clip (`base_clip_id`, e.g. `cremad_07`) is the clip_id
minus its `_literal`/`_director` suffix. 9 clips x 2 paths = 18 tasks, 54 takes per model.

## Output contract
- `data/tasks.json` — final version, schema frozen, consumed by both Generation and Grading
- `data/clips/<clip_id>.mp4` — one file per clip_id referenced in tasks.json

## Acceptance criteria
- [ ] At least 5 clips, each with a visible face and clean audio
- [ ] Every clip has exactly 3 rounds, each round's instruction logically compounds on the last
- [ ] Every round has expected_retained_traits and expected_new_traits filled in (not empty)
- [ ] original_duration_sec matches the actual file duration
- [ ] tasks.json is valid JSON (run `python3 -m json.tool data/tasks.json` to check)

## Do not touch
generation/, grading/, writeup/
