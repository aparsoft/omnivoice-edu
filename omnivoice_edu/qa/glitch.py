"""Finds the mechanical "tsch", click, hole or stutter inside a word that Whisper and wav2vec2 do not hear.

A word recogniser is trained to understand speech in spite of noise, so it is the wrong ear for a noise. This check asks
the voice model itself. The take is turned back into OmniVoice's audio tokens, a few frames are hidden at a time, and
the model says how likely the real ones are, given the text, the voice and everything around them. A sound the
model would never put there gets a low probability. A small network reads those numbers together with the take's
spectrum (10 bands, 5 ms steps) and gives every 5 ms a score. The take's score is its highest one.

The network (``glitch.npz``, three copies averaged, 0.7 MB) was trained on takes with planted glitches: noise bursts,
swapped and replaced audio tokens, removed frames, "sh" sounds cut in from other lines, repeated pieces and digital
clicks. How well it does, and what it does not hear, is measured in ``README_VOICE_QA.md``.

It needs no phonemes and no language rules. It judges one line at a time, as OmniVoice made it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from ..config import SAMPLE_RATE, settings
from ..errors import InvalidRequest
from ..model import GPU_LOCK, get_model
from ..text import preprocess_text_for_tts
from ..voices import get_voice_clone_prompt

LINE = 1.0  # a take at or over this score has a glitch
MAX_SECONDS = 45.0
STEP = 0.005  # s between two scores
HIDE, PERIOD = 3, 9  # frames hidden at a time, and how far apart; every frame is hidden HIDE times
WEIGHTS = Path(__file__).with_name("glitch.npz")

_HOP = int(STEP * SAMPLE_RATE)
_WINDOW = 2 * _HOP
_FFT = 512
_EDGES = (80, 300, 700, 1300, 2200, 3300, 4500, 6000, 7500, 9000, 11800)  # Hz
_net: Optional[list] = None


def samples(path: str) -> np.ndarray:
    """The recording as OmniVoice's own kind of audio (24 kHz mono), at one loudness."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    x = np.frombuffer(out.stdout[: len(out.stdout) // 4 * 4], np.float32)
    if out.returncode or len(x) < 0.2 * SAMPLE_RATE:
        raise InvalidRequest(f"Not a readable recording: {out.stderr.decode(errors='replace')[:200] or 'too short'}")
    if len(x) > MAX_SECONDS * SAMPLE_RATE:
        raise InvalidRequest(f"The recording is over {MAX_SECONDS:.0f} s: check one sentence at a time")
    loud = float(np.sqrt((x**2).mean()))
    if loud < 1e-5:
        raise InvalidRequest("The recording is silent")
    return x * (0.1 / loud)


def spectrum(x: np.ndarray, n: int) -> np.ndarray:
    """dB in ten bands, bands x ``n`` steps of 5 ms."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (_HOP // 2, 8 * _HOP)), _WINDOW)[::_HOP][:n]
    power = np.abs(np.fft.rfft(frames * np.hanning(_WINDOW), _FFT)) ** 2
    f = np.fft.rfftfreq(_FFT, 1 / SAMPLE_RATE)
    return np.stack(
        [10 * np.log10(power[:, (f >= a) & (f < b)].mean(1) + 1e-6) for a, b in zip(_EDGES, _EDGES[1:])]
    ).astype(np.float32)


@torch.inference_mode()
def surprise(x: np.ndarray, text: str, voice: str, ref_text: Optional[str]) -> np.ndarray:
    """How unexpected each 40 ms of the take is to OmniVoice: for each of its 8 codebooks, minus the log-probability of
    the real token, the entropy of the guess, and the distance to the best guess. 24 x frames."""
    model = get_model()
    tokenizer, hidden_id = model.audio_tokenizer, model.config.audio_mask_id
    prompt = get_voice_clone_prompt(voice, ref_text)
    hop = tokenizer.config.hop_length
    audio = torch.from_numpy(x[: len(x) // hop * hop].astype(np.float32))[None, None].to(tokenizer.device)
    codes = tokenizer.encode(audio).audio_codes[0]
    n = codes.shape[1]
    inputs = model._prepare_inference_inputs(text, n, prompt.ref_text, prompt.ref_audio_tokens, None, None, True)
    ids = inputs["input_ids"].repeat(PERIOD, 1, 1)
    size = ids.shape[2]
    at = torch.arange(n, device=codes.device)
    hidden = torch.stack([((at - k) % PERIOD) < HIDE for k in range(PERIOD)])
    ids[:, :, size - n :] = torch.where(hidden[:, None], hidden_id, codes)
    everything = torch.ones(PERIOD, 1, size, size, dtype=torch.bool, device=ids.device)
    out = model(input_ids=ids, audio_mask=inputs["audio_mask"].repeat(PERIOD, 1), attention_mask=everything)
    logits = out.logits[:, :, size - n :].float()
    logits[..., hidden_id] = -float("inf")
    guess = logits.log_softmax(-1)
    real = guess.gather(-1, codes[None, :, :, None].expand(PERIOD, -1, -1, 1))[..., 0]
    entropy = -(guess.exp() * guess.nan_to_num(neginf=0.0)).sum(-1)
    best = guess.max(-1)[0]
    share = hidden[:, None].float() / HIDE
    real, entropy, best = ((v * share).sum(0) for v in (real, entropy, best))
    return torch.cat([-real, entropy, best - real]).cpu().numpy().astype(np.float32)


class Net(torch.nn.Module):
    """Dilated convolutions over about 0.45 s of the take."""

    def __init__(self, features: int, width: int = 48):
        super().__init__()
        conv = torch.nn.Conv1d
        self.i = conv(features, width, 1)
        self.l = torch.nn.ModuleList(conv(width, 2 * width, 7, padding=3 * d, dilation=d) for d in (1, 2, 4, 8))
        self.o = conv(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.i(x)
        for layer in self.l:
            x = x + torch.nn.functional.glu(layer(x), 1)
        return self.o(x)[:, 0]


def _load() -> list[tuple[Any, torch.Tensor, torch.Tensor]]:
    """[(network, mean, spread)]: the three copies."""
    global _net
    if _net is None:
        loaded = []
        with np.load(WEIGHTS, allow_pickle=False) as z:
            for k in sorted({name.split(".")[0] for name in z.files}):
                part = {
                    n.split(".", 1)[1]: torch.from_numpy(z[n].astype(np.float32))
                    for n in z.files
                    if n.startswith(f"{k}.")
                }
                mean, spread = part.pop("mu"), part.pop("sd")
                net = Net(len(mean))
                net.load_state_dict(part)
                loaded.append((net.eval().to(settings.device), mean.to(settings.device), spread.to(settings.device)))
        _net = loaded
    return _net


@torch.inference_mode()
def curve(bands: np.ndarray, odd: np.ndarray) -> np.ndarray:
    """The score of every 5 ms, from ``spectrum`` and ``surprise``."""
    x = np.concatenate([bands / 20, np.log1p(odd.repeat(bands.shape[1] // odd.shape[1], 1))])
    x = torch.from_numpy(x.astype(np.float32)).to(settings.device)
    return torch.stack([net(((x - mean) / spread)[None])[0] for net, mean, spread in _load()]).mean(0).cpu().numpy()


def peaks(scores: np.ndarray, line: float = LINE, apart: float = 0.12) -> list[tuple[float, float]]:
    """[(seconds, score)] of the places at or over ``line``, the worst first, each at least ``apart`` s from a worse one."""
    out: list[tuple[float, float]] = []
    for k in np.argsort(-scores):
        if scores[k] < line or len(out) == 5:
            break
        if all(abs(k * STEP - t) >= apart for t, _ in out):
            out.append((round(float(k * STEP), 2), round(float(scores[k]), 1)))
    return out


def listen(path: str, spoken: str, voice: str, ref_text: Optional[str] = None) -> dict:
    """``{"score", "at", "places"}`` of one take. ``spoken`` is the line as the voice was sent it."""
    x = samples(path)
    text = preprocess_text_for_tts(spoken).strip()
    with GPU_LOCK:
        odd = surprise(x, text, voice, ref_text)
        scores = curve(spectrum(x, odd.shape[1] * 8), odd)
    k = int(scores.argmax())
    return {"score": round(float(scores[k]), 2), "at": round(k * STEP, 2), "places": peaks(scores)}
