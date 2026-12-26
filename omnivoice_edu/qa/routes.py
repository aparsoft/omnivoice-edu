"""``POST /takes/check`` judges takes a caller already has; ``POST /tts/best`` records takes until one is good."""

from __future__ import annotations

import base64
import json
import logging
import os
import tempfile
from contextlib import AsyncExitStack
from typing import Optional

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import BaseModel, Field, model_validator

from ..config import SAMPLE_RATE
from ..errors import InvalidRequest
from ..listening.routes import _on_disk, _turn
from ..synthesis import SynthesisRequest, synthesize
from ..voices import resolve_voice_path
from . import takes as judge
from .lexicon import Lexicon

logger = logging.getLogger(__name__)
router = APIRouter(tags=["takes"])
MAX_TAKES = 16
MAX_TEXT = 500


class BestTakeRequest(BaseModel):
    """JSON body of ``/tts/best``: one line, and how the voice should say it."""

    text: str = Field(
        ..., min_length=1, max_length=MAX_TEXT, description="One sentence, as the listener should hear it"
    )
    ref_audio_path: str = Field(..., description="The voice: a file name inside the server's voices directory")
    ref_text: Optional[str] = Field(None, description="Transcript of the voice file")
    num_step: int = Field(32, ge=1, le=128)
    speed: float = Field(1.0, gt=0.0, le=5.0)
    volume: float = Field(3.0, gt=0.0, le=10.0)
    takes: int = Field(3, ge=1, le=MAX_TAKES, description="Takes recorded before the first choice")
    max_takes: int = Field(7, ge=1, le=MAX_TAKES, description="Takes recorded when none of the first is clean")
    lexicon: dict = Field(default_factory=dict, description="Extra say_as, hear_as, must_hear, same_sound words")
    keep_all: bool = Field(False, description="Return the audio of every take, not only of the best")

    @model_validator(mode="after")
    def _enough(self):
        self.max_takes = max(self.takes, self.max_takes)
        return self


@router.post("/takes/check")
async def check_takes(
    request: Request,
    audio: list[UploadFile] = File(..., description="One or more takes of the same line"),
    text: str = Form(..., min_length=1, max_length=MAX_TEXT, description="The line, as the listener should hear it"),
    ref_audio_path: str = Form(..., description="The voice the takes were made with"),
    ref_text: Optional[str] = Form(None),
    lexicon: str = Form("{}", description="Extra say_as, hear_as, must_hear, same_sound words, as JSON"),
):
    """A report on each take, and which one is the best."""
    if len(audio) > MAX_TAKES:
        raise InvalidRequest(f"At most {MAX_TAKES} takes at a time")
    try:
        extra = json.loads(lexicon)
    except ValueError:
        extra = None
    if not isinstance(extra, dict):
        raise InvalidRequest("lexicon must be a JSON object")
    own, voice, reports = Lexicon(extra), resolve_voice_path(ref_audio_path), []
    async with AsyncExitStack() as files:
        for upload in audio:
            path = await files.enter_async_context(_on_disk(upload))
            reports.append(await _turn("take check", request, judge.check, path, text, voice, ref_text, own))
    return judge.verdict(reports)


def _record(req: SynthesisRequest, text: str, own: Lexicon) -> tuple[bytes, dict]:
    """One new take and its report."""
    wav, _ = synthesize(req)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav)
    try:
        return wav, judge.check(f.name, text, req.ref_audio_path, req.ref_text, own)
    finally:
        os.remove(f.name)


@router.post("/tts/best")
async def best_take(request: Request, body: BestTakeRequest):
    """Record ``takes`` takes, and more up to ``max_takes`` while none is clean; answer with the best one.

    Each take waits for its own turn, so a line that needs many takes does not hold up the other callers.
    """
    own = Lexicon(body.lexicon)
    req = SynthesisRequest(
        text=own.spoken(body.text), ref_audio_path=resolve_voice_path(body.ref_audio_path), ref_text=body.ref_text,
        num_step=body.num_step, speed=body.speed, volume=body.volume, skip_chunking=True,
    )  # fmt: skip
    made: list[tuple[bytes, dict]] = []
    while len(made) < body.takes or (len(made) < body.max_takes and not any(r["clean"] for _, r in made)):
        made.append(await _turn("best take", request, _record, req, body.text, own))
    out = judge.verdict([r for _, r in made])
    logger.info("Best of %d takes: %d (%s)", len(made), out["best"], "ok" if out["ok"] else "has a problem")
    say = lambda wav: base64.b64encode(wav).decode("ascii")  # noqa: E731
    out |= {"audio_base64": say(made[out["best"]][0]), "sample_rate": SAMPLE_RATE}
    if body.keep_all:
        out["all_audio_base64"] = [say(wav) for wav, _ in made]
    return out
