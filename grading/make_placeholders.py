#!/usr/bin/env python3
"""Build placeholder inputs under grading/placeholder/ so score.py can be tested before
Person B's real audio and Person A's real clips exist. Never writes to data/ or generation/.

  placeholder/clips/<clip_id>.mp4        SyncNet's example.avi trimmed to original_duration_sec
  placeholder/outputs/silent_a/...       silent round_<n>.wav (exact original duration)
  placeholder/outputs/silent_b/...       silent round_<n>.wav (+0.5 s, to exercise duration_match)
  placeholder/outputs/sanity_audio/...   round 1 = clip's own audio (in sync), round 2 = same
                                         audio delayed 0.4 s (out of sync), round 3 = quieter + slower
"""

import json
import os
import subprocess

import librosa
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "placeholder")
SR = 16000
SOURCE_VIDEO = os.path.join(REPO_ROOT, "syncnet_python", "data", "example.avi")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def main():
    with open(os.path.join(REPO_ROOT, "data", "tasks.json")) as f:
        tasks = json.load(f)["tasks"]
    clips_dir = os.path.join(OUT, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    for task in tasks:
        clip_id, dur = task["clip_id"], float(task["original_duration_sec"])
        rounds = [r["round"] for r in task["rounds"]]
        video = os.path.join(clips_dir, f"{clip_id}.mp4")
        ffmpeg("-i", SOURCE_VIDEO, "-t", f"{dur:.3f}", "-c:v", "libx264", "-c:a", "aac", video)

        src_wav = os.path.join(clips_dir, f"{clip_id}_src.wav")
        ffmpeg("-i", video, "-vn", "-ac", "1", "-ar", str(SR), src_wav)
        audio, _ = librosa.load(src_wav, sr=SR, mono=True)
        os.remove(src_wav)
        delayed = np.concatenate([np.zeros(int(0.4 * SR), dtype=audio.dtype), audio])[: len(audio)]
        slower = librosa.effects.time_stretch(audio, rate=0.85) * 0.4
        sanity = {1: audio, 2: delayed, 3: slower}

        for model_id, make in {
            "silent_a": lambda n: np.zeros(int(round(dur * SR)), dtype=np.float32),
            "silent_b": lambda n: np.zeros(int(round((dur + 0.5) * SR)), dtype=np.float32),
            "sanity_audio": lambda n: sanity[min(n, 3)],
        }.items():
            d = os.path.join(OUT, "outputs", model_id, clip_id)
            os.makedirs(d, exist_ok=True)
            for n in rounds:
                sf.write(os.path.join(d, f"round_{n}.wav"), make(n), SR, subtype="PCM_16")
    print(f"placeholders written to {OUT}")


if __name__ == "__main__":
    main()
