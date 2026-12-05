"""Settings shared by the Modal app (modal_indextts2.py) and generate.py's backend.

Kept free of the `modal` import so generate.py can read them (and log them) in a dry run on
a machine without Modal installed. Every value here is logged in each take's api_params, so
changing one regenerates every indextts2 clip.
"""

APP_NAME = "indextts2"
CLASS_NAME = "IndexTTS2Speaker"

# Code: github.com/index-tts/index-tts, main on 2026-09-30. The repo now defaults to
# IndexTTS-2.5; IndexTTS-2 is still served by indextts/infer_v2.py.
REPO_URL = "https://github.com/index-tts/index-tts"
REPO_COMMIT = "d9e41aac89fd00b3d71497fddb287b7f24613712"

# Weights: huggingface.co/IndexTeam/IndexTTS-2, pinned revision (last change 2026-01-20).
WEIGHTS_REPO = "IndexTeam/IndexTTS-2"
WEIGHTS_REVISION = "740dcaff396282ffb241903d150ac011cd4b1ede"

GPU = "L40S"

# Generation settings (also logged). emo_alpha 0.6: the repo README recommends ~0.6 or lower
# when emotion comes from text, for natural speech. The seed makes reruns repeatable.
EMO_ALPHA = 0.6
SEED = 0
