"""IndexTTS2 on Modal (Tier 3), used by generate.py's `indextts2` backend.

IndexTTS2 (bilibili, https://github.com/index-tts/index-tts) is zero-shot TTS: it speaks a
text in the voice of a reference recording. Its only free-text direction channel is
`emo_text`, which a bundled Qwen model turns into 8 emotion scores (happy, angry, sad, afraid,
disgusted, melancholic, surprised, calm). generate.py sends the actor's original audio as the
voice reference and the director's notes as `emo_text`, every round.

Deploy once (builds the GPU image; the first build takes a while):
    python3 -m modal deploy generation/modal_indextts2.py

Weights (IndexTeam/IndexTTS-2, plus the auxiliary models the repo fetches into
<model_dir>/hf_cache) are downloaded into a Modal volume on first use and reused after that.

Smoke test on one clip without the rest of the pipeline:
    python3 -m modal run generation/modal_indextts2.py --video data/clips/1052_IOM_SAD_XX.mp4 \
        --text "I'm on my way to the meeting" --emo-text "Say it angrily."
"""
from __future__ import annotations

import os

import modal

from indextts2_config import (  # noqa: F401
    APP_NAME, CLASS_NAME, EMO_ALPHA, GPU, REPO_COMMIT, REPO_URL, SEED, WEIGHTS_REPO,
    WEIGHTS_REVISION,
)

REPO_DIR = "/opt/index-tts"
WEIGHTS_DIR = "/weights"
MODEL_DIR = f"{WEIGHTS_DIR}/IndexTTS-2-{WEIGHTS_REVISION[:12]}"

# The repo's lockfile (Python <3.12, torch 2.8 built for CUDA 12.8), installed with `uv sync`
# into the image's own Python so Modal can import it.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04", add_python="3.11")
    # clang: Modal's bundled Python builds C extensions with clang if a package has no wheel.
    .apt_install("git", "ffmpeg", "build-essential", "clang", "curl")
    .pip_install("uv")
    .run_commands(
        f"git clone {REPO_URL} {REPO_DIR}",
        f"git -C {REPO_DIR} checkout {REPO_COMMIT}",
        # The repo's .python-version asks for 3.11.13, which would make uv download its own
        # Python; use the image's 3.11 instead (the lockfile allows >=3.10,<3.12).
        f"cd {REPO_DIR} && UV_PROJECT_ENVIRONMENT=/usr/local UV_PYTHON_DOWNLOADS=never "
        "uv sync --frozen --no-install-project --python /usr/local/bin/python",
        # The lockfile pins protobuf 3.19.6 (for keras/tensorboard, unused at inference), but
        # Modal's own container runtime needs >= 3.20 and crash-loops without it.
        "uv pip install --system --python /usr/local/bin/python 'protobuf==4.25.8'",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TZ": "UTC"})
    # Last: the shared settings module is mounted at run time (no image rebuild when it changes).
    .add_local_python_source("indextts2_config")
)

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("indextts2-weights", create_if_missing=True)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS_DIR: weights},
    timeout=1800,  # per call: covers a cold start that also downloads weights
    scaledown_window=300,  # keep the model loaded between rounds of a run
)
class IndexTTS2Speaker:
    @modal.enter()
    def load(self) -> None:
        import sys

        os.chdir(REPO_DIR)
        sys.path.insert(0, REPO_DIR)
        self._ensure_weights()

        from indextts.infer_v2 import IndexTTS2

        # README's IndexTTS2 settings: full precision, no custom CUDA kernel, no DeepSpeed.
        self.tts = IndexTTS2(
            cfg_path=f"{MODEL_DIR}/config.yaml",
            model_dir=MODEL_DIR,
            use_fp16=False,
            use_cuda_kernel=False,
            use_deepspeed=False,
        )
        # The constructor fetched any missing auxiliary models into MODEL_DIR/hf_cache.
        weights.commit()

    @staticmethod
    def _ensure_weights() -> None:
        # Written only after the download finishes, so a container killed mid-download leaves
        # no sentinel and the next one resumes (snapshot_download skips finished files).
        done = os.path.join(MODEL_DIR, ".download_complete")
        if os.path.exists(done):
            return
        from huggingface_hub import snapshot_download

        snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=MODEL_DIR)
        with open(done, "w") as f:
            f.write(f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}\n")
        weights.commit()

    @modal.method()
    def run(self, source: bytes, source_kind: str, text: str, emo_text: str) -> dict:
        """Speak `text` in the voice of `source`, with emotion from `emo_text`.

        source: the voice reference, a video whose audio track is extracted, or a WAV.
        Returns {"wav": 16-bit mono WAV bytes, "sample_rate": int,
                 "emotion_vector": {emotion: score} that emo_text produced (before emo_alpha)}.
        """
        import random
        import shutil
        import subprocess
        import tempfile

        import numpy as np
        import soundfile as sf
        import torch

        work = tempfile.mkdtemp()
        try:
            src = os.path.join(work, "source.mp4" if source_kind == "video" else "source.wav")
            with open(src, "wb") as f:
                f.write(source)
            ref = os.path.join(work, "reference.wav")
            if source_kind == "video":
                subprocess.run(
                    ["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-vn", "-ac", "1", ref],
                    check=True,
                )
            else:
                shutil.copy(src, ref)

            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            # Same as infer(use_emo_text=True, emo_text=...), done here so the scores are logged.
            emotion = self.tts.qwen_emo.inference(emo_text)
            out = os.path.join(work, "out.wav")
            self.tts.infer(
                spk_audio_prompt=ref,
                text=text,
                output_path=out,
                emo_vector=list(emotion.values()),
                emo_alpha=EMO_ALPHA,
                use_random=False,
            )
            data, sr = sf.read(out, dtype="int16", always_2d=True)
            mono = data.mean(axis=1).astype("int16") if data.shape[1] > 1 else data[:, 0]
            final = os.path.join(work, "final.wav")
            sf.write(final, mono, sr, subtype="PCM_16")
            with open(final, "rb") as f:
                return {
                    "wav": f.read(),
                    "sample_rate": sr,
                    "emotion_vector": {k: round(float(v), 4) for k, v in emotion.items()},
                }
        finally:
            shutil.rmtree(work, ignore_errors=True)


@app.local_entrypoint()
def smoke_test(video: str, text: str, emo_text: str = "Say it angrily.",
               out: str = "indextts2_smoke.wav") -> None:
    """One take of one clip in the actor's voice; writes it to `out`."""
    with open(video, "rb") as f:
        source = f.read()
    result = IndexTTS2Speaker().run.remote(source, "video", text, emo_text)
    with open(out, "wb") as f:
        f.write(result["wav"])
    print(f"wrote {out} ({len(result['wav'])} bytes, {result['sample_rate']} Hz); "
          f"emotion: {result['emotion_vector']}")
