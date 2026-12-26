"""One report per take, and the choice between takes of the same line.

A report has two lists. ``problems`` are faults a listener would call wrong: a glitch, a wrong word, a wrong sound. A take
with one is never good enough. ``doubts`` are weaker signs (a rushed word, a long hold, a stop inside a phrase) that are
often wrong about a right take: they choose between takes, and tell a person where to listen.
"""

from __future__ import annotations

import functools
import json
import re
import statistics
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .. import __version__
from ..config import SAMPLE_RATE
from ..listening import sounds, whisper
from . import delivery as D
from . import glitch, phonemes, words
from .lexicon import SAID_RIGHT, Lexicon

PASS = 0.92  # of the words must match
BREAK = 0.40  # s of silence that counts as a stop
HELD = 0.20  # s a consonant may be held inside a phrase

_HINDI = re.compile(r"[\u0900-\u097f]")
_TWICE = re.compile(r"s(?=[ptkmnlw])", re.I)  # a first sound that can be said twice: "s-spin"
_HISS = re.compile(r"[szxcj]|th|t(?=[uir])", re.I)


def language_of(text: str) -> str:
    """ "hi" for a line with Devanagari in it, else "en"."""
    return "hi" if _HINDI.search(text) else "en"


@functools.lru_cache(maxsize=1)
def usual() -> dict:
    """How long the voice takes for a word, and the sounds it uses for it, measured in approved films."""
    return json.loads(Path(__file__).with_name("usual.json").read_text(encoding="utf-8"))


# ── what the sound alone shows ────────────────────────────────────────────────────────────────────────────────
def stops(x: np.ndarray, least: float = BREAK) -> list[tuple[float, float]]:
    """(start, end) of the silences inside a take, each ``least`` s or longer."""
    win = SAMPLE_RATE // 100
    n = len(x) // win
    rms = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1)) + 1e-9
    loud = np.where(20 * np.log10(rms / np.percentile(rms, 95)) > -32)[0]
    return [
        ((a + 1) / 100, b / 100) for a, b in zip(loud.tolist(), loud[1:].tolist()) if (b - a - 1) / 100 >= least - 1e-9
    ]


def breaks(text: str, x: np.ndarray) -> list[str]:
    """Stops inside a phrase: the long silences beyond the line's own punctuation marks, the longest last to go."""
    marks = len(re.findall(r"[,.:;?!\u0964\u2013\u2014](?=\s)", text))
    extra = sorted(stops(x), key=lambda s: s[0] - s[1])[marks:]
    return [f"stops for {b - a:.2f} s inside a phrase at {a:.2f} s" for a, b in sorted(extra)]


def said_twice(text: str, x: np.ndarray) -> list[str]:
    """The line's first sound said twice, "s-spin it about": two hisses where the words have one."""
    if not _TWICE.match(text) or _HISS.search(" ".join(text.split()[:3])[1:]):
        return []
    n = SAMPLE_RATE // 50
    on = np.flatnonzero(np.abs(x) > 0.02 * np.abs(x).max())
    x = x[on[0] if len(on) else 0 :][: SAMPLE_RATE // 2]
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    rows = [np.abs(np.fft.rfft(x[i : i + n] * np.hanning(n))) ** 2 for i in range(0, len(x) - n, n)]
    loud = max((r.sum() for r in rows), default=0) * 1e-3
    hiss = "".join("s" if r[f > 4000].sum() > max(r[(f > 100) & (f < 3000)].sum(), loud) else "." for r in rows)
    return ["the first sound is said twice"] if len(re.findall(r"s{3,}", hiss)) > 1 else []


def levels(x: np.ndarray, rate: int) -> list[float]:
    """dBFS every 5 ms."""
    n = rate // 200
    rows = x[: len(x) // n * n].reshape(-1, n)
    return (20 * np.log10(np.sqrt((rows**2).mean(axis=1)) + 1e-7)).tolist()


# ── what the phoneme model hears ──────────────────────────────────────────────────────────────────────────────
def align(table: np.ndarray, seconds: float, vocabulary: list[str], said) -> tuple[list[D.Sound], list[D.Word]]:
    """(the sounds heard with their times, the line's words with theirs)."""
    step = seconds / len(table)
    heard, before = [], None
    for k, i in enumerate(table.argmax(-1).tolist()):
        if i != before and not vocabulary[i].startswith("<"):
            heard.append((vocabulary[i], k * step))
        before = i
    column = {t: i for i, t in enumerate(vocabulary)}
    ids, owner = [], []
    for k, (_, ph) in enumerate(said):
        for p in ph:
            for t in [p] if p in column else [c for c in p if c in column]:
                ids.append(column[t])
                owner.append(k)
    timed: list[D.Word] = []
    if ids and len(ids) * 2 < len(table):
        from torchaudio import functional as F

        path, _ = F.forced_align(torch.from_numpy(table.copy())[None], torch.tensor([ids]), blank=0)
        spans = F.merge_tokens(path[0], torch.ones_like(path[0], dtype=torch.float))
        for k, (w, ph) in enumerate(said):
            mine = [s for s, o in zip(spans, owner) if o == k]
            if mine:
                timed.append((w, mine[0].start * step, mine[-1].end * step, len(phonemes.shape(ph))))
    return heard, timed


def _said_right(problem: str) -> bool:
    return any(
        problem == f"an extra syllable near {w!r} (heard /{s}/)" for w, forms in SAID_RIGHT.items() for s in forms
    )


def read_sounds(path: str, text: str, lexicon: Lexicon) -> dict:
    """The English checks that need the phoneme model: ``{"problems", "doubts", "held", "timed", "odd_words"}``."""
    apart = D.letters_apart(words.plain_numbers(text))
    said = lexicon.sounds(apart)
    table, n = sounds.table(path)
    heard, timed = align(table, n / sounds.RATE, sounds.vocabulary(), said)
    level = levels(sounds.samples(path), sounds.RATE)
    tokens = [p for p, _ in heard]
    marked = phonemes.stressed(lexicon.reference(apart))
    spoken = D.word_sounds(heard, timed)
    problems = (
        phonemes.problems(said, tokens)
        + phonemes.slurred(marked, tokens)
        + phonemes.popped(marked, tokens)
        + lexicon.not_heard(apart, tokens)
    )
    extra, repeats = D.extra_syllables(said, tokens), D.broken_repeats(text, tokens)
    thrice = re.search(r"\b([a-z']+)(?:[-, ]+\1\b){2,}[.?!]?$", text.lower())
    if thrice and not repeats:  # the repeats sound the same, so none of them has a sound the others lack
        extra = [p for p in extra if f"near {thrice[1]!r}" not in p]
    held = phonemes.held(text, heard)
    doubts = (
        [p for p in extra if not _said_right(p)]
        + repeats
        + D.lone_clicks(level, heard)
        + D.broken_flow(level)
        + D.lost_endings(said, heard, timed)
        + D.broken_words(said, heard, timed)
        + D.rushed_words(timed, usual()["times"])
        + D.rushed_letters(text, timed, level)
        + D.lost_letters(text, spoken)
        + [
            f"{pair!r} said apart: {s * 1000:.0f} ms of silence at {t:.2f} s"
            for s, pair, t in D.open_joins(text, timed, level)
        ]
    )
    odd = D.odd_words(said, spoken, usual()["sounds"])
    return {"problems": problems, "doubts": doubts, "held": held, "timed": timed, "odd_words": odd}


# ── the report ────────────────────────────────────────────────────────────────────────────────────────────────
def _word_at(timed: list[D.Word], t: float) -> Optional[str]:
    """The word being said at ``t``, None in a pause or when the words have no times."""
    near = [(max(a - t, t - b, 0.0), w) for w, a, b, _ in timed]
    return min(near)[1] if near and min(near)[0] <= 0.08 else None


def check(path: str, text: str, voice: str, ref_text: Optional[str] = None, lexicon: Optional[Lexicon] = None) -> dict:
    """Everything that can be said about one take of one line."""
    lexicon, language = lexicon or Lexicon(), language_of(text)
    x = glitch.samples(path)
    noise = glitch.listen(path, lexicon.spoken(text), voice, ref_text)
    heard = whisper.text(path, language, False)["text"].strip()
    want, got = lexicon.folded(text), lexicon.folded(heard)
    match, stray = words.score(want, got, language)
    problems, doubts = [], []

    def add(to: list, kind: str, *what: str, **more) -> None:
        to.extend({"check": kind, "what": w, **more} for w in what)

    read = read_sounds(path, text, lexicon) if language == "en" else {}
    timed = read.get("timed", [])
    for at, score in noise["places"]:
        word = _word_at(timed, at)
        add(
            problems,
            "glitch",
            f"a glitch at {at:.2f} s" + (f' in "{word}"' if word else ""),
            at=at,
            score=score,
            word=word,
        )
    if match < PASS or stray:
        add(problems, "words", f"heard {heard!r} (match {match:.2f}, {stray} added)")
    else:
        first = [words.norm(t, language)[:1] for t in (want, words.best_reading(want, got, language))]
        if first[0] != first[1] and match < 1:
            add(problems, "words", f"the first word was heard as {' '.join(first[1]) or 'nothing'!r}")
    add(problems, "sounds", *read.get("problems", []), *(said_twice(text, x) if language == "en" else []))
    if language == "en":
        add(doubts, "delivery", *read["doubts"])
        if read["held"][0] > HELD:
            seconds, at, where = read["held"]
            add(doubts, "held", f"{where} held for {seconds:.2f} s at {at:.2f} s", at=at)
    else:
        add(doubts, "delivery", *D.broken_flow(levels(x, SAMPLE_RATE)))
    add(doubts, "breaks", *breaks(text, x))
    return {
        "ok": not problems,
        "clean": not problems and not doubts,
        "problems": problems,
        "doubts": doubts,
        "glitch": noise["score"],
        "glitch_at": noise["at"],
        "heard": heard,
        "match": match,
        "seconds": round(len(x) / SAMPLE_RATE, 2),
        "odd_words": [{"word": w, "should_be": a, "heard": b} for _, w, a, b in read.get("odd_words", [])],
    }


def order(reports: list[dict]) -> list[int]:
    """The takes from best to worst: fewest problems, fewest doubts, then the cleanest sound, the best match, and the
    length nearest to the middle one."""
    middle = statistics.median(r["seconds"] for r in reports)

    def key(i: int) -> tuple:
        r = reports[i]
        noise = max(r["glitch"], glitch.LINE - 4)  # below that, one clean take is as good as another
        serious = [d for d in r["doubts"] if d["check"] != "held"]
        return len(r["problems"]), len(serious), len(r["doubts"]), round(noise), -r["match"], abs(r["seconds"] - middle)

    return sorted(range(len(reports)), key=key)


def verdict(reports: list[dict]) -> dict:
    """``{"best", "ok", "clean", "order", "takes", "checker"}``: ``ok`` is false when even the best take has a problem.
    ``checker`` is the version that judged: a caller that keeps verdicts asks again when it changes."""
    ranked = order(reports)
    best = reports[ranked[0]]
    return {
        "best": ranked[0],
        "ok": best["ok"],
        "clean": best["clean"],
        "order": ranked,
        "takes": reports,
        "checker": __version__,
    }
