#!/usr/bin/env python3
"""Build placeholder inputs under grading/placeholder/ so score.py can be tested before
Person B's real audio and Person A's real clips exist. Never writes to data/ or generation/.

Speech is synthesized locally with espeak-ng (`apt-get install espeak-ng`) from each task's
`script`, with the round's trait tags realized as: lower/higher_pitch -> espeak pitch 25/75,
louder/quieter -> gain x2.5/x0.4, pause_after_<word> -> 300 ms break after <word>.

  placeholder/clips/<source_file name>         SyncNet's example.avi trimmed to original_duration_sec
  placeholder/outputs/obedient/...         every trait so far (retained + new), stretched to fit
  placeholder/outputs/forgetful/...        only the round's NEW traits (drops retained ones), fits
  placeholder/outputs/wrong_words/...      every trait so far, but a different CREMA-D sentence
                                           and 0.6 s too long
  placeholder/outputs/silent/...           digital silence at the exact original duration
"""

import json
import os
import re
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "placeholder")
SR = 16000
SOURCE_VIDEO = os.path.join(REPO_ROOT, "syncnet_python", "data", "example.avi")
BASE_PEAK = 0.3
GAIN = {"louder": 2.5, "quieter": 0.4}
PITCH = {"lower_pitch": 25, "higher_pitch": 75}
OTHER_SENTENCE = "The airplane is almost full"  # CREMA-D TAI, not used by any task


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def _espeak(text, pitch, wpm):
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(["espeak-ng", "-m", "-v", "en-us", "-p", str(pitch), "-s", str(wpm),
                        "-w", tmp.name, text], check=True)
        y, _ = librosa.load(tmp.name, sr=SR, mono=True)
    return librosa.effects.trim(y, top_db=40)[0]


def speak(text, traits, target_sec):
    pitch = next((PITCH[t] for t in traits if t in PITCH), 50)
    gain = float(np.prod([GAIN[t] for t in traits if t in GAIN]))
    for t in traits:
        m = re.fullmatch(r"pause_after_(\w+)", t)
        if m:
            text = re.sub(rf"\b({m.group(1)})\b", r'\1 <break time="300ms"/>', text, count=1)
    target = int(round(target_sec * SR))
    # Fit the take to the clip with espeak's own speaking rate (a phase-vocoder stretch of
    # robotic speech makes it unintelligible to Whisper), then a small residual stretch.
    y = _espeak(text, pitch, 160)
    y = _espeak(text, pitch, int(np.clip(160 * len(y) / (0.92 * target), 80, 450)))
    if len(y) > target:
        y = librosa.effects.time_stretch(y, rate=len(y) / target)
    lead = (target - len(y)) // 2
    y = np.pad(y, (max(0, lead), 0))
    y = np.pad(y, (0, max(0, target - len(y))))[:target]
    return (y / (np.max(np.abs(y)) + 1e-9) * BASE_PEAK * gain).astype(np.float32)


def main():
    with open(os.path.join(REPO_ROOT, "data", "tasks.json")) as f:
        tasks = json.load(f)["tasks"]
    clips_dir = os.path.join(OUT, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    for task in tasks:
        clip_id, dur = task["clip_id"], float(task["original_duration_sec"])
        script = task.get("script") or task.get("line_text")
        ffmpeg("-i", SOURCE_VIDEO, "-t", f"{dur:.3f}", "-c:v", "libx264", "-c:a", "aac",
               os.path.join(clips_dir, os.path.basename(task.get("source_file") or f"{clip_id}.mp4")))
        for rnd in task["rounds"]:
            n = rnd["round"]
            so_far = rnd["expected_retained_traits"] + rnd["expected_new_traits"]
            takes = {
                "obedient": speak(script, so_far, dur),
                "forgetful": speak(script, rnd["expected_new_traits"], dur),
                "wrong_words": speak(OTHER_SENTENCE, so_far, dur + 0.6),
                "silent": np.zeros(int(round(dur * SR)), dtype=np.float32),
            }
            for model_id, y in takes.items():
                d = os.path.join(OUT, "outputs", model_id, clip_id)
                os.makedirs(d, exist_ok=True)
                sf.write(os.path.join(d, f"round_{n}.wav"), y, SR, subtype="PCM_16")
    print(f"placeholders written to {OUT}")


if __name__ == "__main__":
    main()
