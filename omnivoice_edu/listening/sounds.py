"""The one phoneme model: what sounds a recording is made of, frame by frame (20 ms).

It answers with the model's whole score table (log-probabilities, frames x phonemes), not with a verdict: what counts as
a wrong, held or rushed sound is the caller's rule, and stays in the caller's repository.
"""

from __future__ import annotations

import functools
import gc
import io
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from ..config import settings
from ..errors import InvalidRequest

logger = logging.getLogger(__name__)

RATE = 16000
_loaded: Optional[tuple[Any, Any, str]] = None  # (feature extractor, model, device)


def is_loaded() -> Optional[str]:
    return settings.phoneme_model if _loaded else None


def _load():
    global _loaded
    if _loaded is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        device = settings.asr_device or settings.device
        logger.info("Loading the phoneme model …")
        fe = Wav2Vec2FeatureExtractor.from_pretrained(settings.phoneme_model)
        # dtype is named: transformers 5 would otherwise follow the checkpoint's
        model = (
            Wav2Vec2ForCTC.from_pretrained(settings.phoneme_model, dtype=torch.float32)
            .to(device)
            .eval()
        )
        _loaded = (fe, model, device)
        logger.info("Phoneme model loaded on %s", device)
    return _loaded


def unload() -> None:
    global _loaded
    if _loaded is None:
        return
    _loaded = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Phoneme model unloaded")


@functools.lru_cache(maxsize=1)
def vocabulary() -> list[str]:
    """The phoneme of each column of the score table."""
    from huggingface_hub import hf_hub_download

    ids = json.loads(
        Path(hf_hub_download(settings.phoneme_model, "vocab.json")).read_text(
            encoding="utf-8"
        )
    )
    return [t for t, _ in sorted(ids.items(), key=lambda kv: kv[1])]


def samples(path: str) -> np.ndarray:
    """A recording as 16 kHz mono samples."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    if out.returncode or len(out.stdout) < 4 * 400:  # 400 samples: the model's window
        raise InvalidRequest(
            f"Not a readable recording: {out.stderr.decode(errors='replace')[:200] or 'too short'}"
        )
    return np.frombuffer(out.stdout, np.float32)


def table(path: str) -> tuple[np.ndarray, int]:
    """(log-probabilities, float32, frames x phonemes; the number of samples heard)."""
    x = samples(path)
    fe, model, device = _load()
    with torch.inference_mode():
        v = fe(x, sampling_rate=RATE, return_tensors="pt").input_values.to(device)
        return model(v).logits.log_softmax(-1)[0].cpu().numpy(), len(x)


def scores(path: str) -> tuple[bytes, int]:
    """``table`` as a ``.npy`` file, and the number of samples heard."""
    rows, n = table(path)
    buf = io.BytesIO()
    np.save(buf, rows, allow_pickle=False)
    return buf.getvalue(), n
