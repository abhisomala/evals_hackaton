#!/usr/bin/env python3
"""Reference "models" built from the REAL clips, to calibrate the scorer without any TTS output.
Writes grading/reference/outputs/<ref_model>/<clip_id>/round_<n>.wav (gitignored):

  original_audio  the clip's own soundtrack (ceiling: real speech, truly in sync)
  other_actor     a different actor's recording of the same sentence, untouched
                  (what a correct but un-synced dub looks like)
  silence         digital silence at the original duration (floor)

All three rounds of a clip are the same audio, so only Lock, duration and same_words are
meaningful here; trait checks are not.

  python grading/make_reference.py
  python grading/score.py --outputs-dir grading/reference/outputs --results grading/reference/results.csv
"""

import json
import os
import subprocess

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "reference", "outputs")
SR = 16000


def extract(video, wav):
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1",
                    "-ar", str(SR), "-c:a", "pcm_s16le", wav], check=True)


def main():
    with open(os.path.join(REPO_ROOT, "data", "tasks.json")) as f:
        tasks = json.load(f)["tasks"]
    for i, task in enumerate(tasks):
        video = os.path.join(REPO_ROOT, task["source_file"])
        others = [t for t in tasks[i + 1:] + tasks[:i]
                  if t["script"] == task["script"] and t["actor"] != task["actor"]]
        if not others:
            raise SystemExit(f"no other actor speaks the line of {task['clip_id']}")
        other_video = os.path.join(REPO_ROOT, others[0]["source_file"])
        for rnd in task["rounds"]:
            name = f"round_{rnd['round']}.wav"
            extract(video, os.path.join(OUT, "original_audio", task["clip_id"], name))
            extract(other_video, os.path.join(OUT, "other_actor", task["clip_id"], name))
            silent = os.path.join(OUT, "silence", task["clip_id"], name)
            os.makedirs(os.path.dirname(silent), exist_ok=True)
            sf.write(silent, np.zeros(int(task["original_duration_sec"] * SR), dtype=np.float32),
                     SR, subtype="PCM_16")
        print(task["clip_id"], "other_actor <-", others[0]["clip_id"])


if __name__ == "__main__":
    main()
