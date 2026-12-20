"""HTTP endpoints of the listening models. A recording comes in as an upload: callers never name a path on this disk."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import Response

from ..config import settings
from ..errors import InvalidRequest, ListeningFailed, TTSError
from ..turns import turns
from . import sounds, whisper

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/listen", tags=["listening"])


def state() -> dict:
    return {
        "available": whisper.available(),
        "whisper": settings.whisper_model,
        "whisper_loaded": whisper.is_loaded(),
        "phonemes": settings.phoneme_model,
        "phonemes_loaded": sounds.is_loaded() is not None,
        "gpu_gb": (
            round(torch.cuda.memory_reserved() / 1e9, 1)
            if torch.cuda.is_available()
            else 0.0
        ),
    }


@asynccontextmanager
async def _on_disk(audio: UploadFile):
    """The upload as a temporary file, removed afterwards (ffmpeg needs a file, with its real ending)."""
    data = await audio.read()
    if not data:
        raise InvalidRequest("The recording is empty")
    if len(data) > settings.max_upload_mb * 2**20:
        raise InvalidRequest(f"The recording is over {settings.max_upload_mb} MB")
    suffix = Path(audio.filename or "").suffix
    suffix = suffix if suffix[1:].isalnum() and len(suffix) <= 6 else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
    try:
        yield f.name
    finally:
        os.remove(f.name)


async def _turn(what: str, request: Request, fn, *args):
    """``turns.run``, with a model's own error told to the caller word for word: it may retry with other options."""
    try:
        return await turns.run(what, request, fn, *args)
    except TTSError:
        raise
    except Exception as exc:
        logger.exception("%s failed", what)
        raise ListeningFailed(f"{type(exc).__name__}: {exc}") from exc


@router.post("/words")
async def words(
    request: Request,
    audio: UploadFile = File(..., description="The recording"),
    model: Optional[str] = Form(
        None, description="A Whisper model name; the server's own by default"
    ),
    options: str = Form(
        "{}",
        description='stable-ts transcribe options as JSON, e.g. {"language": "en"}',
    ),
):
    """What was said, with the start and end of every word (stable-ts)."""
    try:
        opts = json.loads(options)
    except ValueError:
        opts = None
    if not isinstance(opts, dict):
        raise InvalidRequest("options must be a JSON object")
    async with _on_disk(audio) as path:
        return await _turn("word times", request, whisper.words, path, model, opts)


@router.post("/text")
async def text(
    request: Request,
    audio: UploadFile = File(..., description="The recording"),
    language: Optional[str] = Form(
        None, description="e.g. 'en'; found by Whisper when left out"
    ),
    word_times: bool = Form(False, description="Also the start and end of every word"),
):
    """What was said (transformers pipeline)."""
    async with _on_disk(audio) as path:
        return await _turn("text", request, whisper.text, path, language, word_times)


@router.post("/sounds")
async def sound_scores(
    request: Request, audio: UploadFile = File(..., description="The recording")
):
    """The phoneme model's score table as a NumPy ``.npy`` file: log-probabilities, frames x phonemes, float32."""
    async with _on_disk(audio) as path:
        table, n = await _turn("sounds", request, sounds.scores, path)
    return Response(
        table, media_type="application/octet-stream", headers={"X-Samples": str(n)}
    )


@router.get("/sounds/vocabulary")
async def vocabulary():
    """The phoneme of each column of the score table."""
    return {"phonemes": await asyncio.to_thread(sounds.vocabulary)}


def _unload_all() -> None:
    whisper.unload()
    sounds.unload()


async def unload_when_idle(every: float = 20.0) -> None:
    """Give GPU memory back when nobody asks: the spare memory between jobs after ``every`` seconds, the listening
    models after ``settings.listen_idle`` seconds."""
    tidied = turns.last_used
    while True:
        await asyncio.sleep(every)
        last = turns.last_used
        idle = time.monotonic() - last
        if turns.running or turns.waiting or idle < every:
            continue
        if settings.listen_idle and idle >= settings.listen_idle and (whisper.is_loaded() or sounds.is_loaded()):
            await turns.run("unload", None, _unload_all)
        elif last != tidied and torch.cuda.is_available():
            await turns.run("tidy", None, torch.cuda.empty_cache)
        else:
            continue
        turns.last_used = tidied = last
