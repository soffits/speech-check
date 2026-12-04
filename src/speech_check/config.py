from __future__ import annotations

import os
from pathlib import Path

ASR_MODELS = {
    "small": "nyralabs/CrisperWhisper2.0_small",
    "medium": "nyralabs/CrisperWhisper2.0_medium",
    "turbo": "nyralabs/CrisperWhisper2.0_turbo",
    "large": "nyralabs/CrisperWhisper2.0_large",
}
DEFAULT_ASR_MODEL = "medium"
PHONE_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
LANGUAGES = ("en", "fr")


def home() -> Path:
    return Path(os.environ.get("SPEECH_CHECK_HOME", "~/.cache/speech-check")).expanduser()


def configure_environment(*, offline: bool) -> None:
    root = home()
    os.environ["HF_HOME"] = str(root / "hf")
    os.environ["CRISPERWHISPER_CACHE"] = str(root / "crisperwhisper")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
