"""Step-Audio-EditX on Modal (Tier 3), used by generate.py's `step-audio-editx` backend.

Step-Audio-EditX (StepFun, https://github.com/stepfun-ai/Step-Audio-EditX) edits an existing
recording: each call takes audio + its transcript and applies one labelled edit (emotion,
style, speed, ...) or re-voices a new text in the same voice ("clone"). generate.py chains
those calls round by round, so each round edits the previous take.

Deploy once (builds the GPU image; first build takes a while):
    python3 -m modal deploy generation/modal_step_audio.py

Weights (stepfun-ai/Step-Audio-EditX + stepfun-ai/Step-Audio-Tokenizer from Hugging Face) are
downloaded into a Modal volume on first use and reused after that.

Smoke test on one clip without the rest of the pipeline:
    python3 -m modal run generation/modal_step_audio.py --video data/clips/1052_IOM_SAD_XX.mp4 \
        --text "I'm on my way to the meeting" --edit-type style --edit-info loudly
"""
from __future__ import annotations

import os

import modal

from step_audio_config import APP_NAME, CLASS_NAME, GPU, REPO_COMMIT, REPO_URL  # noqa: F401

REPO_DIR = "/opt/step-audio-editx"

WEIGHTS_DIR = "/weights"
MODEL_REPO = "stepfun-ai/Step-Audio-EditX"
TOKENIZER_REPO = "stepfun-ai/Step-Audio-Tokenizer"
MODEL_PATH = f"{WEIGHTS_DIR}/Step-Audio-EditX"
TOKENIZER_PATH = f"{WEIGHTS_DIR}/Step-Audio-Tokenizer"

SAMPLE_RATE = 24000  # Step-Audio-EditX always returns 24 kHz

# Mirrors the repo's Dockerfile (Python 3.12, `uv sync` from its lockfile), but installs into
# the image's own Python so Modal can import it. CUDA 12.8 base: the lockfile pins
# nvidia-cuda-nvrtc-cu12>=12.8 and torch>=2.9.1 (built for CUDA 12.8).
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
    # clang: Modal's bundled Python compiles C extensions with clang, and some locked packages
    # (e.g. hdbscan) ship no Linux wheel, so they build from source.
    .apt_install("git", "git-lfs", "ffmpeg", "sox", "libsox-dev", "build-essential", "clang", "curl")
    .pip_install("uv")
    .run_commands(
        f"git clone {REPO_URL} {REPO_DIR}",
        f"git -C {REPO_DIR} checkout {REPO_COMMIT}",
        # uv sync into the system interpreter (/usr/local) instead of a project venv.
        f"cd {REPO_DIR} && UV_PROJECT_ENVIRONMENT=/usr/local uv sync --frozen --no-install-project",
    )
    .env({
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",  # set by the repo's tts_infer.py
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "TZ": "UTC",
    })
    # Last: the shared settings module is mounted at run time (no image rebuild when it changes).
    .add_local_python_source("step_audio_config")
)

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("step-audio-editx-weights", create_if_missing=True)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS_DIR: weights},
    timeout=1800,  # per call: covers a cold start that also downloads weights
    scaledown_window=300,  # keep the model loaded between rounds of a run
)
class StepAudioEditX:
    @modal.enter()
    def load(self) -> None:
        import sys

        os.chdir(REPO_DIR)  # tts.py imports config/ and stepvocoder/ relative to the repo
        sys.path.insert(0, REPO_DIR)
        self._ensure_weights()

        from tokenizer import StepAudioTokenizer
        from tts import StepAudioTTS

        tokenizer = StepAudioTokenizer(TOKENIZER_PATH, model_source="local")
        # Defaults from the repo's tts_infer.py CLI.
        self.tts = StepAudioTTS(
            MODEL_PATH,
            tokenizer,
            model_source="local",
            gpu_memory_utilization=0.5,
            max_model_len=3072,
            dtype="bfloat16",
            max_num_seqs=1,
            cosyvoice_dtype="bfloat16",
        )

    @staticmethod
    def _ensure_weights() -> None:
        # The sentinel is written only after both downloads finish, so a container killed
        # mid-download leaves no sentinel and the next one resumes the download
        # (snapshot_download skips files already complete) instead of loading partial weights.
        done = os.path.join(WEIGHTS_DIR, ".download_complete")
        if os.path.exists(done):
            return
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL_REPO, local_dir=MODEL_PATH)
        snapshot_download(TOKENIZER_REPO, local_dir=TOKENIZER_PATH)
        with open(done, "w") as f:
            f.write(f"{MODEL_REPO}\n{TOKENIZER_REPO}\n")
        weights.commit()

    @modal.method()
    def run(self, source: bytes, source_kind: str, prompt_text: str, ops: list[dict]) -> dict:
        """Apply `ops` in order, each to the previous step's output.

        source: the input audio (a WAV take) or a video whose audio track is extracted.
        prompt_text: transcript of the input audio.
        ops: [{"edit_type": "style", "edit_info": "loudly"}, ...] or
             [{"edit_type": "clone", "target_text": "I think... I have ..."}]
        Returns {"wav": 16-bit mono WAV bytes at 24 kHz, "text": final transcript, "steps": [...]}.
        """
        import shutil
        import subprocess
        import tempfile

        import soundfile as sf

        work = tempfile.mkdtemp()
        try:
            src = os.path.join(work, "source.mp4" if source_kind == "video" else "source.wav")
            with open(src, "wb") as f:
                f.write(source)
            current = os.path.join(work, "step_0.wav")
            if source_kind == "video":
                subprocess.run(
                    ["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-vn", "-ac", "1", current],
                    check=True,
                )
            else:
                shutil.copy(src, current)

            text = prompt_text
            steps = []
            for i, op in enumerate(ops, 1):
                if op["edit_type"] == "clone":
                    audio, sr = self.tts.clone(
                        prompt_wav_path=current, prompt_text=text, target_text=op["target_text"]
                    )
                    text = op["target_text"]
                else:
                    audio, sr = self.tts.edit(
                        prompt_wav_path=current,
                        prompt_text=text,
                        edit_type=op["edit_type"],
                        edit_info=op.get("edit_info"),
                        target_text=op.get("target_text"),
                    )
                out = os.path.join(work, f"step_{i}.wav")
                sf.write(out, audio.detach().float().cpu().numpy().reshape(-1), sr, subtype="PCM_16")
                steps.append({**op, "sample_rate": sr})
                current = out

            final = os.path.join(work, "final.wav")
            data, sr = sf.read(current, dtype="int16", always_2d=True)
            sf.write(final, data.mean(axis=1).astype("int16") if data.shape[1] > 1 else data[:, 0],
                     sr, subtype="PCM_16")
            with open(final, "rb") as f:
                return {"wav": f.read(), "text": text, "steps": steps}
        finally:
            shutil.rmtree(work, ignore_errors=True)


@app.local_entrypoint()
def smoke_test(video: str, text: str, edit_type: str = "style", edit_info: str = "loudly",
               out: str = "step_audio_smoke.wav") -> None:
    """One edit on one clip's audio; writes the result to `out`."""
    with open(video, "rb") as f:
        source = f.read()
    result = StepAudioEditX().run.remote(
        source, "video", text, [{"edit_type": edit_type, "edit_info": edit_info}]
    )
    with open(out, "wb") as f:
        f.write(result["wav"])
    print(f"wrote {out} ({len(result['wav'])} bytes); steps: {result['steps']}")
