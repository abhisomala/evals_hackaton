"""Settings shared by the Modal app (modal_step_audio.py) and generate.py's backend.

Kept free of the `modal` import so generate.py can read them (and log them) in a dry run on
a machine without Modal installed.
"""

APP_NAME = "step-audio-editx"
CLASS_NAME = "StepAudioEditX"

# Pinned so the benchmark always runs the same code. Bump deliberately: the commit is logged
# in every take's api_params, so changing it regenerates every clip.
REPO_URL = "https://github.com/stepfun-ai/Step-Audio-EditX"
REPO_COMMIT = "a652e87052c109e26f616d60971376ff47a829d4"  # main on 2026-04-09

# The GPU the app is deployed on. A constant, not an env var, so the value logged with each take
# is the one actually deployed. README: 12 GB minimum, 16 GB "safer"; StepFun tested on an L40S.
# Changing it means redeploying, and (since it is logged) regenerating every clip.
GPU = "L40S"
