"""The listening endpoints and the shared weights, with the models faked. No GPU, no server, no downloads.

Run: python -m tests.test_listening
"""

import asyncio
import io
import json

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from omnivoice_edu import api
from omnivoice_edu.errors import InvalidRequest
from omnivoice_edu.listening import routes, sounds, whisper

# without its lifespan: nothing loads OmniVoice here
web = TestClient(api.app, raise_server_exceptions=False)


def _wav(seconds=0.5, rate=24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, 0.1 * np.sin(np.arange(int(seconds * rate)) / 20), rate, format="WAV")
    return buf.getvalue()


def _with(module, **fakes):
    """Put ``fakes`` on ``module`` for the length of a with block."""

    class Swap:
        def __enter__(self):
            self.old = {k: getattr(module, k) for k in fakes}
            [setattr(module, k, v) for k, v in fakes.items()]

        def __exit__(self, *a):
            [setattr(module, k, v) for k, v in self.old.items()]

    return Swap()


def test_health_tells_the_queue_and_the_listening_models():
    h = web.get("/health").json()
    assert h["queue"]["waiting"] == 0 and h["queue"]["running"] is None
    assert (
        h["listening"]["whisper"] == "large-v3-turbo"
        and h["listening"]["whisper_loaded"] is None
    )
    assert h["listening"]["phonemes_loaded"] is False


def test_words_passes_the_recording_the_model_and_the_options():
    seen = {}

    def fake(path, model, options):
        seen.update(
            path=path, data=open(path, "rb").read(), model=model, options=options
        )
        return {"text": "hi", "language": "en", "segments": []}

    with _with(whisper, words=fake):
        r = web.post(
            "/listen/words",
            files={"audio": ("take.mp3", b"abc")},
            data={"options": json.dumps({"language": "en"}), "model": "large-v3"},
        )
    assert r.status_code == 200 and r.json()["text"] == "hi"
    assert seen["data"] == b"abc" and seen["path"].endswith(".mp3")
    assert seen["model"] == "large-v3" and seen["options"] == {"language": "en"}
    assert not __import__("os").path.exists(seen["path"])  # the copy is gone


def test_text_passes_the_language_and_the_wish_for_times():
    with _with(
        whisper, text=lambda path, language, times: {"text": f"{language} {times}"}
    ):
        r = web.post(
            "/listen/text",
            files={"audio": ("a.wav", b"abc")},
            data={"language": "hi", "word_times": "true"},
        )
        assert r.json() == {"text": "hi True"}
        assert web.post("/listen/text", files={"audio": ("a.wav", b"abc")}).json() == {
            "text": "None False"
        }


def test_sounds_come_back_as_numbers_with_the_length():
    table = np.arange(6, dtype=np.float32).reshape(2, 3)
    buf = io.BytesIO()
    np.save(buf, table)
    with _with(sounds, scores=lambda path: (buf.getvalue(), 640)):
        r = web.post("/listen/sounds", files={"audio": ("a.wav", b"abc")})
    assert (np.load(io.BytesIO(r.content)) == table).all() and r.headers[
        "X-Samples"
    ] == "640"


def test_a_model_s_own_error_reaches_the_caller_word_for_word():
    def nan(*a):
        raise ValueError("Expected parameter logits ... found invalid values: nan")

    with _with(whisper, words=nan):
        r = web.post("/listen/words", files={"audio": ("a.wav", b"abc")})
    assert (
        r.status_code == 500
        and "ValueError" in r.json()["detail"]
        and "nan" in r.json()["detail"]
    )


def test_bad_uploads_and_options_are_refused_by_name():
    assert web.post("/listen/words", files={"audio": ("a.wav", b"")}).status_code == 400
    for options in ("not json", "[1]"):
        r = web.post(
            "/listen/words",
            files={"audio": ("a.wav", b"abc")},
            data={"options": options},
        )
        assert r.status_code == 400 and "JSON object" in r.json()["detail"]
    r = web.post(
        "/listen/words",
        files={"audio": ("a.wav", b"abc")},
        data={"options": '{"save_path": "/x"}'},
    )
    assert r.status_code == 400 and "save_path" in r.json()["detail"]
    r = web.post("/listen/sounds", files={"audio": ("a.wav", b"not a recording")})
    assert r.status_code == 400 and "readable" in r.json()["detail"]


def test_samples_are_16_khz_mono(tmp=None):
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(_wav(0.5))
        f.flush()
        x = sounds.samples(f.name)
    assert x.dtype == np.float32 and abs(len(x) - 8000) <= 2


def test_an_unknown_whisper_model_is_refused_before_anything_is_dropped():
    dropped = []
    with _with(whisper, unload=lambda: dropped.append(1)):
        try:
            whisper._load("../../etc/passwd")
            raise AssertionError("accepted")
        except InvalidRequest as e:
            assert "large-v3-turbo" in str(e)
    assert not dropped


def _pair():
    """A tiny Whisper in both programs, the transformers one in half precision, holding the same weights."""
    import whisper as oa
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    torch.manual_seed(1)
    d = oa.model.ModelDimensions(80, 1500, 32, 2, 2, 100, 448, 32, 2, 2)
    ours = oa.model.Whisper(d)
    cfg = WhisperConfig(
        vocab_size=100, num_mel_bins=80, d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=128, decoder_ffn_dim=128, pad_token_id=0, bos_token_id=1,
        eos_token_id=2, decoder_start_token_id=3,
    )  # fmt: skip
    theirs = WhisperForConditionalGeneration(cfg).half()
    ours.decoder.positional_embedding.data.zero_()  # torch.empty: whatever was in memory, NaN too
    t = dict(theirs.named_parameters())
    for name, layer in ours.named_modules():
        if isinstance(layer, (oa.model.Linear, oa.model.Conv1d)):
            for k, p in layer.named_parameters():
                p.data = (
                    p.data.half().float()
                )  # like the checkpoint: half precision, widened
                t[whisper.hf_name(f"{name}.{k}")].data.copy_(p.data)
    return ours, theirs


def test_every_layer_is_read_from_one_copy():
    ours, theirs = _pair()
    import whisper as oa

    layers = [
        m for m in ours.modules() if isinstance(m, (oa.model.Linear, oa.model.Conv1d))
    ]
    before = {n: p.data.clone() for n, p in ours.named_parameters()}
    assert whisper._share(ours, theirs) == len(layers) == 2 + 2 * 6 + 2 * 10
    pointers = {p.data_ptr() for p in theirs.parameters()}
    assert all(m.weight.data_ptr() in pointers for m in layers)
    assert all(
        torch.equal(p.data.float(), before[n]) for n, p in ours.named_parameters()
    )  # no number changed


def test_a_layer_that_differs_keeps_its_own_copy():
    ours, theirs = _pair()
    theirs.model.encoder.layers[0].fc1.weight.data[0, 0] += 1
    n = whisper._share(*_pair())
    assert whisper._share(ours, theirs) == n - 1
    assert ours.encoder.blocks[0].mlp[0].weight.dtype == torch.float32


def test_weights_are_held_in_half_precision_only_when_nothing_is_lost():
    ours, _ = _pair()
    ours.encoder.blocks[0].mlp[0].weight.data[0, 0] = 1.0000001  # has no half-precision twin
    before = {n: p.data.clone() for n, p in ours.named_parameters()}
    whisper._halve(ours)
    assert ours.encoder.blocks[0].mlp[0].weight.dtype == torch.float32
    assert ours.encoder.blocks[1].mlp[0].weight.dtype == torch.float16
    assert ours.encoder.ln_post.weight.dtype == torch.float32  # norms compute in full precision
    assert all(torch.equal(p.data.float(), before[n]) for n, p in ours.named_parameters())


def test_a_silent_recording_s_odd_numbers_become_plain_json():
    out = whisper._plain({"a": [float("nan"), np.float32(0.5), (1, float("inf"))], "b": "x", "c": None})
    assert out == {"a": [None, 0.5, [1, None]], "b": "x", "c": None}


def test_idle_models_leave_the_gpu():
    import dataclasses

    gone = []

    async def go():
        task = asyncio.create_task(routes.unload_when_idle(every=0.02))
        await asyncio.sleep(0.2)
        task.cancel()

    fast = dataclasses.replace(routes.settings, listen_idle=0.03)
    from omnivoice_edu.turns import Turns

    with (
        _with(routes, settings=fast, turns=Turns(1)),
        _with(
            whisper,
            is_loaded=lambda: None if gone else "x",
            unload=lambda: gone.append(1),
        ),
    ):
        asyncio.run(go())
    assert gone == [1]


if __name__ == "__main__":
    from tests.runner import run_tests

    run_tests(globals())
