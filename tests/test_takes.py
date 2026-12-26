"""Judging takes: the pure checks, the report, the choice between takes and the endpoints. No GPU, no models.

Run: python -m tests.test_takes
"""

import base64
import json
import shutil

import numpy as np

from omnivoice_edu.config import SAMPLE_RATE, settings
from omnivoice_edu.errors import InvalidRequest
from omnivoice_edu.qa import delivery, glitch, phonemes, routes, takes, words
from omnivoice_edu.qa.lexicon import Lexicon
from tests.runner import run_tests
from tests.test_listening import _wav, _with, web

LINE = "Heat flows from hot to cold."
GOOD = {
    "problems": [],
    "doubts": [],
    "held": (0.0, 0.0, ""),
    "timed": [("Heat", 0.0, 0.3, 3), ("flows", 0.3, 0.8, 4)],
    "odd_words": [],
}


def _set(**values):
    """The server's (frozen) settings with other values for the length of a with block."""
    return _with(settings_holder, **values)


class _Holder:
    def __getattr__(self, name):
        return getattr(settings, name)

    def __setattr__(self, name, value):
        object.__setattr__(settings, name, value)


settings_holder = _Holder()


def _report(problems=0, doubts=0, noise=-5.0, match=1.0, seconds=2.0):
    some = lambda n, kind: [{"check": kind, "what": "x"}] * n  # noqa: E731
    return {
        "ok": not problems, "clean": not problems and not doubts, "problems": some(problems, "glitch"),
        "doubts": some(doubts, "delivery"), "glitch": noise, "match": match, "seconds": seconds,
    }  # fmt: skip


def _judged(text=LINE, heard=LINE, noise=(), sounds=GOOD, x=None, **more):
    """``takes.check`` with the models' answers given."""
    x = np.full(SAMPLE_RATE, 0.1, np.float32) if x is None else x
    ear = {"score": noise[0][1] if noise else -5.0, "at": noise[0][0] if noise else 0.0, "places": list(noise)}
    with (
        _with(glitch, samples=lambda p: x, listen=lambda *a: ear),
        _with(takes, read_sounds=lambda *a: sounds),
        _with(takes.whisper, text=lambda *a: {"text": heard}),
    ):
        return takes.check("t.wav", text, "v.wav", **more)


# ── the glitch network ────────────────────────────────────────────────────────────────────────────────────────
def test_the_shipped_weights_load_and_score_every_5_ms():
    with _set(device="cpu"), _with(glitch, _net=None):
        nets = glitch._load()
        out = glitch.curve(np.zeros((10, 80), np.float32), np.ones((24, 10), np.float32))
    assert len(nets) == 3 and out.shape == (80,) and np.isfinite(out).all()


def test_peaks_are_apart_and_the_worst_comes_first():
    s = np.full(400, -5.0)
    s[100], s[105], s[300] = 3.0, 2.0, 9.0
    assert glitch.peaks(s) == [(1.5, 9.0), (0.5, 3.0)]
    assert glitch.peaks(np.full(400, 0.9)) == []


def test_spectrum_has_one_column_for_every_step():
    assert glitch.spectrum(np.random.rand(SAMPLE_RATE).astype(np.float32), 200).shape == (10, 200)


def test_a_recording_that_cannot_be_judged_is_refused():
    import tempfile
    from pathlib import Path

    if not shutil.which("ffmpeg"):
        return
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        for data, why in ((b"junk" * 50, "readable"), (_wav(60), "one sentence")):
            p.write_bytes(data)
            try:
                glitch.samples(str(p))
                raise AssertionError(f"accepted: {why}")
            except InvalidRequest as e:
                assert why in str(e), e
        p.write_bytes(_wav(1))
        x = glitch.samples(str(p))
        assert len(x) == SAMPLE_RATE and abs(np.sqrt((x**2).mean()) - 0.1) < 1e-3


# ── words ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_whisper_writes_the_same_words_another_way():
    for said, heard in (
        ("It weighs twenty-five grams.", "It weighs 25 g."),
        ("The colour is grey.", "The color is gray."),
        ("The labelled fibre has sulphur in it.", "The labeled fiber has sulfur in it."),
        ("The son of Oersted.", "The sun of Ersted."),
        ("Water boils at one hundred degrees Celsius.", "Water boils at 100°C."),
        ("Its speed is ten metres per second.", "Its speed is 10 m/s."),
        ("Five m plus three.", "5m plus 3."),
        ("Two plus three equals five.", "2 + 3 = 5"),
        ("Three fourths of a cake.", "3/4 of a cake."),
        ("The area is nine square centimetres.", "The area is 9 cm²."),
    ):
        assert words.score(said, heard)[0] == 1.0, (said, heard, words.score(said, heard))
    for said, heard in (("It is five metres long.", "It is 6 m long."), ("Two plus three equals five.", "2 - 3 = 5")):
        assert words.score(said, heard)[0] < takes.PASS, (said, heard)
    assert words.score(LINE, "Heat flows from hot to hold.")[0] < takes.PASS
    assert words.score("आइए, इसे समझते हैं।", "आईए इसे समझते हैं", "hi")[0] == 1.0
    assert words.score("विद्युत धारा तार में बहती है।", "विद्यूत धारातार में बहती है", "hi")[0] == 1.0
    assert words.score("The rain fall is heavy.", "The rainfall is heavy.")[0] == 1.0
    assert words.plain_numbers("3,500 N, 1,00,000 and 10, 20, 30") == "3500 N, one lakh and 10, 20, 30"
    assert words.score("यह पाँच किताबें हैं।", "यह 5 किताबें हैं", "hi")[0] == 1.0


# ── the words that need help ──────────────────────────────────────────────────────────────────────────────────
def test_the_voice_is_sent_the_respelling_and_the_request_can_bring_its_own():
    own = Lexicon({"say_as": {"Quay": "key"}, "must_hear": {"quay": "k iː"}})
    assert own.spoken("Quay and nichrome") == "Key and nai-krome"
    assert own.not_heard("The quay.", "ð ə k iː".split()) == []
    assert own.not_heard("The quay.", "ð ə k w eɪ".split()) == ["'quay' not heard with /kiː/"]
    assert Lexicon().spoken("Quay") == "Quay"
    hindi = Lexicon({"same_sound": {"हड़ियां": "हड्डियाँ", "ऊर्जा": "ऊरजा"}})
    assert hindi.folded("हड़ियां और ऊर्जा, ऊर्जावान") == "हड्डियाँ और ऊरजा, ऊर्जावान"
    for bad in ({"x": {}}, {"say_as": ["a"]}, {"say_as": {"a": 1}}):
        try:
            Lexicon(bad)
            raise AssertionError(f"accepted {bad}")
        except InvalidRequest:
            pass


# ── the sound ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_stop_counts_only_beyond_the_marks_of_the_line():
    x = np.tile(np.sin(np.arange(SAMPLE_RATE) / 5), 3)
    x[SAMPLE_RATE : SAMPLE_RATE + SAMPLE_RATE // 2] = 0
    assert len(takes.breaks("One two three.", x)) == 1
    assert takes.breaks("One, two three.", x) == []


def test_a_consonant_changed_inside_a_word_is_a_wrong_word():
    said = [("cat", ["k", "æ", "t"]), ("sat", ["s", "æ", "t"])]
    assert phonemes.problems(said, "k æ t s æ t".split()) == []
    assert phonemes.problems(said, "k æ t m æ t".split())


def test_letter_names_of_a_figure_are_read_one_by_one():
    assert delivery.letters_apart("the kite ABCD") == "the kite A B C D"


# ── the report ────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_good_take_is_clean():
    r = _judged()
    assert r["ok"] and r["clean"] and r["match"] == 1.0, r


def test_a_glitch_is_a_problem_and_names_its_word():
    r = _judged(noise=[(0.5, 7.2)])
    assert not r["ok"] and r["problems"][0]["word"] == "flows" and r["problems"][0]["at"] == 0.5, r


def test_wrong_words_and_wrong_sounds_are_problems_and_delivery_is_a_doubt():
    assert _judged(heard="Heat flows from hot to")["problems"][0]["check"] == "words"
    assert _judged(sounds=GOOD | {"problems": ["cat heard mat"]})["problems"][0]["check"] == "sounds"
    r = _judged(sounds=GOOD | {"doubts": ["rushed"], "held": (0.46, 1.6, "l>b")})
    assert r["ok"] and not r["clean"] and [d["check"] for d in r["doubts"]] == ["delivery", "held"]


def test_a_hindi_line_is_not_read_by_the_english_sound_checks():
    def never(*a):
        raise AssertionError("English checks on Hindi")

    line, x = "ऊष्मा गर्म से ठंडे की ओर बहती है।", np.full(SAMPLE_RATE, 0.1, np.float32)
    ear = {"score": -5.0, "at": 0.0, "places": []}
    with (
        _with(takes, read_sounds=never),
        _with(glitch, samples=lambda p: x, listen=lambda *a: ear),
        _with(takes.whisper, text=lambda path, lang, times: {"text": line if lang == "hi" else ""}),
    ):
        assert takes.check("t.wav", line, "v.wav")["ok"]


# ── the choice ────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_order_problems_then_doubts_then_noise_then_length():
    r = [_report(problems=1), _report(doubts=1), _report(noise=0.5), _report(seconds=3.0), _report(), _report()]
    assert takes.order(r) == [4, 5, 3, 2, 1, 0]
    v = takes.verdict([_report(problems=2), _report(problems=1)])
    assert v["best"] == 1 and not v["ok"] and not v["clean"]


# ── the endpoints ─────────────────────────────────────────────────────────────────────────────────────────────
def _voice(p):
    return "/voices/" + p


def test_check_judges_every_upload_and_names_the_best():
    seen = []

    def fake(path, text, voice, ref_text, lexicon):
        seen.append((open(path, "rb").read(), text, voice, lexicon.spoken("quay")))
        return _report(problems=len(seen) == 1)

    with _with(routes, resolve_voice_path=_voice), _with(takes, check=fake):
        r = web.post(
            "/takes/check",
            files=[("audio", ("a.wav", b"one")), ("audio", ("b.wav", b"two"))],
            data={"text": LINE, "ref_audio_path": "v.wav", "lexicon": '{"say_as": {"quay": "key"}}'},
        )
    assert r.status_code == 200 and r.json()["best"] == 1 and len(r.json()["takes"]) == 2
    assert seen == [(b"one", LINE, "/voices/v.wav", "key"), (b"two", LINE, "/voices/v.wav", "key")]


def test_check_refuses_what_it_cannot_judge():
    one = [("audio", ("a.wav", b"x"))]
    post = lambda files=one, **d: web.post("/takes/check", files=files, data={"text": LINE} | d).status_code  # noqa: E731
    with _with(routes, resolve_voice_path=_voice):
        assert post() == 422  # no voice
        assert post(ref_audio_path="v.wav", lexicon="[]") == 400
        assert post(ref_audio_path="v.wav", lexicon='{"x": {}}') == 400
        assert post(files=one * 17, ref_audio_path="v.wav") == 400
    assert post(ref_audio_path="../../etc/passwd") == 400


def _best(reports, **body):
    """/tts/best when the takes get these ``reports``, one after the other."""
    left, asked = list(reports), []

    def speak(req):
        asked.append(req)
        return b"wav%d" % len(asked), 1.0

    with _with(routes, resolve_voice_path=_voice, synthesize=speak), _with(takes, check=lambda *a: left.pop(0)):
        r = web.post("/tts/best", json={"text": "The nichrome wire.", "ref_audio_path": "v.wav"} | body)
    return r, asked


def test_best_stops_at_the_first_takes_when_one_is_clean():
    r, asked = _best([_report(doubts=1), _report(), _report(problems=1)], speed=0.8)
    assert r.json()["best"] == 1 and base64.b64decode(r.json()["audio_base64"]) == b"wav2" and len(asked) == 3
    assert asked[0].text == "The nai-krome wire." and asked[0].speed == 0.8 and asked[0].skip_chunking
    assert "all_audio_base64" not in r.json()


def test_best_records_more_until_one_is_clean_and_owns_up_when_none_is():
    r, asked = _best([_report(problems=1)] * 4 + [_report()], keep_all=True)
    assert len(asked) == 5 and r.json()["best"] == 4 and len(r.json()["all_audio_base64"]) == 5
    r, asked = _best([_report(problems=1)] * 9, max_takes=6)
    assert len(asked) == 6 and r.status_code == 200 and r.json()["ok"] is False


def test_the_new_routes_need_the_key_too():
    with _set(api_key="secret"):
        assert web.post("/tts/best", json={"text": "a", "ref_audio_path": "v.wav"}).status_code == 401
        assert web.post("/takes/check", files={"audio": ("a.wav", b"x")}, data={"text": "a"}).status_code == 401


def test_the_word_data_ships_with_the_package():
    u = takes.usual()
    assert len(u["times"]) > 300 and all(len(v) == 2 for v in u["times"].values()) and u["sounds"]
    assert json.dumps(u).count(".wav") == 0


if __name__ == "__main__":
    run_tests(globals())
