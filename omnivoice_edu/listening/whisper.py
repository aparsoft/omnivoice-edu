"""The one Whisper of this machine, read in two ways.

Two programs read Whisper here, and films depend on the exact output of each:

* ``words``  stable-ts on openai-whisper: the word times that Manim's bookmarks are placed by.
* ``text``   the transformers pipeline: the text (and word times) of the science films' ear check, and the text of a
             reference voice that came without one.

Both load the same checkpoint, whose weights are stored in half precision. So the weights are put on the GPU **once**:
``_share`` points every linear and convolution layer of the openai model at the transformers model's tensors, after
checking that each pair is equal to the last bit. What is left over (norms, embeddings) stays in the precision each
program uses by itself, so both give the same output as when they ran alone.
"""

from __future__ import annotations

import gc
import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch

from ..config import settings
from ..errors import InvalidRequest, NotAvailable

logger = logging.getLogger(__name__)

# openai-whisper's layer names -> transformers'
_NAMES = [
    ("token_embedding", "embed_tokens"),
    ("blocks", "layers"),
    ("mlp.0", "fc1"),
    ("mlp.2", "fc2"),
    ("cross_attn.query", "encoder_attn.q_proj"),
    ("cross_attn.key", "encoder_attn.k_proj"),
    ("cross_attn.value", "encoder_attn.v_proj"),
    ("cross_attn.out", "encoder_attn.out_proj"),
    (".attn.query", ".self_attn.q_proj"),
    (".attn.key", ".self_attn.k_proj"),
    (".attn.value", ".self_attn.v_proj"),
    (".attn.out", ".self_attn.out_proj"),
]

# What a caller may set. No file paths, no downloads, nothing that writes to disk.
WORD_OPTIONS = frozenset(
    "language task temperature fp16 initial_prompt condition_on_previous_text beam_size best_of patience "
    "length_penalty compression_ratio_threshold logprob_threshold no_speech_threshold word_timestamps regroup "
    "suppress_silence suppress_word_ts use_word_position q_levels k_size min_word_dur nonspeech_error "
    "only_voice_freq prepend_punctuations append_punctuations suppress_tokens without_timestamps".split()
)


@dataclass
class _Loaded:
    name: str
    words: Any  # openai-whisper model with stable-ts' transcribe
    pipe: (
        Any  # transformers pipeline; None for a model other than settings.whisper_model
    )
    shared: int  # layers read from one copy


_loaded: Optional[_Loaded] = None


def is_loaded() -> Optional[str]:
    return _loaded.name if _loaded else None


def available() -> bool:
    from importlib.util import find_spec

    return find_spec("whisper") is not None and find_spec("stable_whisper") is not None


def hf_name(name: str) -> str:
    for ours, theirs in _NAMES:
        name = name.replace(ours, theirs)
    return "model." + name


def _share(ours: torch.nn.Module, theirs: torch.nn.Module) -> int:
    """Read ``ours``' linear and convolution layers from ``theirs``' tensors. Returns how many layers are shared."""
    import whisper

    tensors = dict(theirs.named_parameters())
    n = 0
    for name, layer in ours.named_modules():
        if not isinstance(layer, (whisper.model.Linear, whisper.model.Conv1d)):
            continue
        pairs = [
            (k, p, tensors.get(hf_name(f"{name}.{k}")))
            for k, p in layer.named_parameters()
        ]
        # .to(): the checkpoint is half precision and the openai model only widened it, so this loses nothing
        if all(
            t is not None
            and t.shape == p.shape
            and torch.equal(p.data.to(t.device, t.dtype), t.data)
            for _, p, t in pairs
        ):
            for _, p, t in pairs:
                p.data = t.data
            n += 1
        else:
            logger.warning(
                "Whisper layer %s differs between the two programs: it keeps its own copy",
                name,
            )
    return n


def _halve(model: torch.nn.Module) -> None:
    """Hold each linear and convolution weight as the checkpoint does, in half precision, when that loses nothing.

    openai-whisper widens them on loading and narrows them again at every step, so the numbers it computes with stay
    the same and large-v3 takes 3 GB of the GPU instead of 6.
    """
    import whisper

    for layer in model.modules():
        if isinstance(layer, (whisper.model.Linear, whisper.model.Conv1d)):
            for p in layer.parameters():
                half = p.data.half()
                if torch.equal(half.to(p.dtype), p.data):
                    p.data = half


def _pipeline():
    from transformers import pipeline

    device = settings.asr_device or settings.device
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    return pipeline(
        "automatic-speech-recognition",
        model=settings.whisper_hf_id,
        dtype=dtype,
        device=device,
    )


def _load(name: str) -> _Loaded:
    """The model ``name``, the only one on the GPU: another one is dropped first."""
    global _loaded
    if _loaded and _loaded.name == name:
        return _loaded
    if not available():
        raise NotAvailable(
            "Whisper is not installed here: pip install 'omnivoice-edu[listening]'"
        )
    import stable_whisper
    import whisper

    if name not in whisper.available_models():
        raise InvalidRequest(
            f"Unknown Whisper model {name!r}; one of {', '.join(whisper.available_models())}"
        )
    unload()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logger.info("Loading Whisper %s …", name)
    device = settings.asr_device or settings.device
    with torch.device(device):  # built where it will live: large-v3 would need 10 GB of normal memory on its way
        ours = stable_whisper.load_model(name, device=device, cpu_preload=False)
    pipe, shared = None, 0
    if name == settings.whisper_model:
        pipe = _pipeline()
        shared = _share(ours, pipe.model)
    _halve(ours)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _loaded = _Loaded(name, ours, pipe, shared)
    logger.info("Whisper %s loaded on %s (%d layers shared)", name, device, shared)
    return _loaded


def unload() -> None:
    global _loaded
    if _loaded is None:
        return
    logger.info("Whisper %s unloaded", _loaded.name)
    _loaded = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pipeline_for_reference_voices():
    """The same Whisper for OmniVoice's own use (a reference voice without its text)."""
    return _load(settings.whisper_model).pipe


def _plain(x: Any) -> Any:
    """``x`` as JSON can say it: NumPy numbers as numbers, NaN and infinity (silence has both) as None."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def words(path: str, model: Optional[str], options: dict) -> dict:
    """stable-ts' result for a recording: ``{"text", "language", "segments": [{"words": [{"word", "start", ...}]}]}``."""
    unknown = sorted(set(options) - WORD_OPTIONS)
    if unknown:
        raise InvalidRequest(f"Unknown transcription options: {', '.join(unknown)}")
    result = _load(model or settings.whisper_model).words.transcribe(path, **options)
    if not isinstance(result, dict):
        result = {
            "text": result.text,
            "language": result.language,
            "segments": result.segments_to_dicts(),
        }
    return _plain({k: result.get(k) for k in ("text", "language", "segments")})


def text(path: str, language: Optional[str], word_times: bool) -> dict:
    """The transformers pipeline's result: ``{"text", "chunks"?: [{"text", "timestamp": [start, end]}]}``."""
    say = {"task": "transcribe", **({"language": language} if language else {})}
    more = {"return_timestamps": "word"} if word_times else {}
    out = _load(settings.whisper_model).pipe(path, generate_kwargs=say, **more)
    chunks = [
        {"text": c["text"], "timestamp": list(c["timestamp"])}
        for c in out.get("chunks", [])
    ]
    return {"text": out["text"], **({"chunks": chunks} if word_times else {})}
