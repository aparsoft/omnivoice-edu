"""Server settings, read once from environment variables at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SAMPLE_RATE = 24000  # OmniVoice's output sample rate (Hz)
MODEL_ID = "k2-fsa/OmniVoice"


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    # GPU processes at the same time (front.py). The second one runs only while callers wait and the machine has room.
    workers: int
    device: str
    dtype: str
    asr_device: Optional[str]
    # The only directory `ref_audio_path` may read from. Requests name a
    # file inside it (e.g. "narrator.wav"); paths that resolve outside it
    # are refused, so API callers cannot make the server read other files.
    voices_dir: Path
    # Encoded voice prompts, persisted across restarts.
    cache_dir: Path
    # Optional shared secret. When set, the TTS endpoints require
    # "Authorization: Bearer <key>"; /health stays open for monitoring.
    api_key: Optional[str]
    # Max chunks synthesized together in one batched generate() call.
    max_batch: int
    # The one Whisper of this machine (listening/whisper.py) and the one phoneme model (listening/sounds.py).
    whisper_model: str
    whisper_hf_id: str
    phoneme_model: str
    # Seconds without a request after which the listening models leave the GPU (they come back on the next one).
    # 0 keeps them loaded.
    listen_idle: float
    # Seconds a request waits for room when another program fills the GPU, before it fails.
    gpu_wait: float
    # Largest recording the listening endpoints take, in MB.
    max_upload_mb: int

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            host=env("OMNIVOICE_HOST", "0.0.0.0"),
            port=int(env("OMNIVOICE_PORT", "8444")),
            workers=max(1, int(env("OMNIVOICE_WORKERS", "2"))),
            device=env("OMNIVOICE_DEVICE", "cuda:0"),
            dtype=env("OMNIVOICE_DTYPE", "float16"),
            asr_device=env("OMNIVOICE_ASR_DEVICE") or None,
            voices_dir=Path(env("OMNIVOICE_VOICES_DIR", "voices")).resolve(),
            cache_dir=Path(
                env("OMNIVOICE_CACHE_DIR", ".cache/voice_prompts")
            ).resolve(),
            api_key=env("OMNIVOICE_API_KEY") or None,
            max_batch=int(env("OMNIVOICE_MAX_BATCH", "8")),
            whisper_model=env("OMNIVOICE_WHISPER_MODEL", "large-v3-turbo"),
            whisper_hf_id=env(
                "OMNIVOICE_WHISPER_HF_ID", "openai/whisper-large-v3-turbo"
            ),
            phoneme_model=env(
                "OMNIVOICE_PHONEME_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft"
            ),
            listen_idle=float(env("OMNIVOICE_LISTEN_IDLE", "900")),
            gpu_wait=float(env("OMNIVOICE_GPU_WAIT", "1800")),
            max_upload_mb=int(env("OMNIVOICE_MAX_UPLOAD_MB", "200")),
        )


settings = Settings.from_env()
