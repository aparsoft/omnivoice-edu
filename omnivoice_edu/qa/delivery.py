"""How a take is spoken: syllables added or lost, stray clicks in silence, rushed words, holes and cut-off words.

Every function is pure and takes plain lists, so the tests need no model:

* ``words``: ``[(word, its sounds)]`` of the text;
* ``heard``: ``[(phoneme, time)]`` as the phoneme model heard them;
* ``timed``: ``[(word, start, end, number of sounds)]`` from forced alignment;
* ``level``: dBFS every 5 ms.
"""

from __future__ import annotations

import difflib
import math
import re

from .phonemes import _VOWELS, shape, twins

Word = tuple[str, float, float, int]  # word, start, end, number of sounds
Sound = tuple[str, float]  # phoneme, time

#: of the word's usual time
RUSHED = 0.69
#: a usual time needs this many takes
MIN_TAKES = 5
#: shorter words vary too much
MIN_SOUNDS = 4
#: s: a gap this long after a word means it ends a phrase, where the voice stretches it
PAUSE = 0.15
#: slipped in between vowels, or written by espeak as the vowel's colour: never an added syllable
_SOFT = set("wjɹlhʔɾ")
_STOPS = set("bdɡgptk")
#: s: a sound this short, then a silence this long, before the line
BLIP, BLIP_GAP = (0.12, 0.4)
#: s of silence before the first word
LATE = 0.4
#: s of silence inside a sentence
LONG_PAUSE = 0.95
#: dBFS in the last 30 ms before a silence: a word that ends by itself is far below
CUT = -17.0


def extra_syllables(words: list[tuple[str, list[str]]], heard: list[str]) -> list[str]:
    """A syllable between two words, or inside one, that the text does not have."""
    want, owner = ([], [])
    for i, (_, ph) in enumerate(words):
        for c in shape(ph):
            want.append(c)
            owner.append(i)
    got, src = ([], [])
    for k, tok in enumerate(heard):
        for c in shape([tok]):
            if c == "V" and got and (got[-1] == "V"):
                continue
            got.append(c)
            src.append(k)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
        if op != "insert" or "V" not in got[j1:j2]:
            continue
        if not any((c != "V" and c not in _SOFT for c in got[j1:j2])):
            continue
        near = words[owner[max(0, i1 - 1)]][0] if owner else "?"
        said = "".join(heard[src[j1] : src[j2 - 1] + 1])
        out.append(f"an extra syllable near {near!r} (heard /{said}/)")
    return out


def broken_repeats(text: str, heard: list[str]) -> list[str]:
    """A word said three or more times in a row at the end must sound the same each time."""
    words = re.findall("[a-z']+", text.lower())
    best = n = 1
    last = 0
    for i in range(1, len(words)):
        n = n + 1 if words[i] == words[i - 1] else 1
        if n >= best and n >= 3:
            best, last = (n, i)
    if best < 3 or last != len(words) - 1:
        return []
    vowel = re.compile("^[aeiouæɑɐəɛɜɪʊʌɔɒyø]")
    hard = [p for p in heard if not vowel.match(p) and p not in {"ɹ", "r", "ɾ", "h", "ʔ"}]
    size = next((k for k in range(1, 7) if len(hard) >= best * k and hard[-k:] * best == hard[-best * k :]), None)
    run = heard[-5 * best :]
    twice = any((a == b and (not vowel.match(a)) for a, b in zip(run, run[1:])))
    if size is None or twice:
        return [f"{words[last]!r} is said {best} times and does not sound the same each time: {' '.join(run)}"]
    return []


def lone_clicks(level: list[float], sounds: list[Sound], step: float = 0.005) -> list[str]:
    """A burst under 70 ms with silence on both sides, inside the sentence and away from every sound."""
    if not level or not sounds:
        return []
    quiet = sorted(level)[len(level) * 3 // 100] + 12
    on = [v > max(quiet, -78) for v in level]
    runs, i = ([], 0)
    while i < len(on):
        j = i
        while j < len(on) and on[j] == on[i]:
            j += 1
        runs.append((on[i], i, j))
        i = j
    out, first = ([], min((t for _, t in sounds)))
    for (_, a, b), (loud, i, j), (_, c, d) in zip(runs, runs[1:], runs[2:]):
        mid = (i + j) / 2 * step
        if not loud or not 2 <= j - i <= 14 or b - a < 8 or (d - c < 2) or (max(level[i:j]) < -60) or (mid < first):
            continue
        if min((abs(t + 0.01 - mid) for _, t in sounds)) < 0.05:
            continue
        after = next(((p, t) for p, t in sounds if t > mid), None)
        if after and after[1] - mid < 0.15 and (after[0][0] in _STOPS):
            continue
        out.append(f"a stray click at {i * step:.2f} s ({(j - i) * step * 1000:.0f} ms, {max(level[i:j]):.0f} dB)")
    return out


def broken_flow(level: list[float], step: float = 0.005) -> list[str]:
    """A blip and a silence before the line, a long silence inside it, or a word cut off at full volume."""
    pool = max(1, round(0.01 / step))
    power = [sum((10 ** (v / 10) for v in level[i : i + pool])) / pool for i in range(0, len(level) - pool + 1, pool)]
    d = [10 * math.log10(p + 1e-12) for p in power]
    runs, i = ([], 0)
    while i < len(d):
        j = i
        while j < len(d) and (d[j] > -60) == (d[i] > -60):
            j += 1
        runs.append((d[i] > -60, i, j))
        i = j
    loud = [(a, b) for on, a, b in runs if on]
    if not loud:
        return []
    out, (a0, b0) = ([], loud[0])
    if a0 / 100 > LATE:
        out.append(f"{a0 / 100:.1f} s of silence before the first word")
    blip = len(loud) > 1 and (b0 - a0) / 100 <= BLIP and ((loud[1][0] - b0) / 100 >= BLIP_GAP)
    if blip:
        out.append(f"a blip at {a0 / 100:.2f} s, then {(loud[1][0] - b0) / 100:.1f} s of silence before the line")
    for on, a, b in runs:
        if on or a < a0:
            continue
        if b <= loud[-1][0] and (b - a) / 100 > LONG_PAUSE and (not (blip and a == b0)):
            out.append(f"{(b - a) / 100:.1f} s of silence inside the line at {a / 100:.2f} s")
        if b - a >= 10 and max(d[max(0, a - 3) : a]) > CUT:
            out.append(f"a word is cut off at {a / 100:.2f} s ({max(d[max(0, a - 3) : a]):.0f} dB, then silence)")
    return out


def lost_endings(words: list[tuple[str, list[str]]], heard: list[Sound], timed: list[Word]) -> list[str]:
    """A word that ends a phrase and has lost its last s or z."""
    out, k = ([], 0)
    for word, ph in words:
        if k >= len(timed) or timed[k][0] != word:
            continue
        start, end = (timed[k][1], timed[k][2])
        after = timed[k + 1][1] if k + 1 < len(timed) else None
        k += 1
        if after is not None and after - end < PAUSE or not ph or ph[-1] not in ("s", "z"):
            continue
        said = [p for p, t in heard if start - 0.06 <= t < (after if after is not None else end + 1)]
        if said and (not any((c in p for p in said[-2:] for c in "szʃʒ"))):
            out.append(f"{word!r} has lost its last /{ph[-1]}/ (heard /{''.join(said)}/)")
    return out


def broken_words(words: list[tuple[str, list[str]]], heard: list[Sound], timed: list[Word]) -> list[str]:
    """A word that comes apart: a hard consonant said once too often, or the vowels it opens with not said."""
    vowel = lambda p: p[0] in _VOWELS
    family = {"d": "t", "ɾ": "t", "θ": "t", "ð": "t", "ɡ": "k", "b": "p"}
    kind = lambda c: family.get(c, c)
    out, k = ([], 0)
    for word, ph in words:
        while k < len(timed) and timed[k][0] != word:
            k += 1
        if k == len(timed):
            break
        _, start, end, _ = timed[k]
        k += 1
        got = [p for p, t in heard if start - 0.001 <= t < end]
        want = [c for c in "".join(ph) if c not in "ːˈˌ"]
        if len(got) > 1 and (not vowel(got[0])) and (got[0] != want[0]):
            got = got[1:]
        for c in dict.fromkeys((p for p in got if p in _STOPS)):
            at = [i for i, p in enumerate(got) if p == c]
            apart = any((any((vowel(p) for p in got[i + 1 : j])) for i, j in zip(at, at[1:])))
            if apart and len(at) > sum((kind(x) == kind(c) for x in want)):
                out.append(f"{word!r} comes apart: /{c}/ said {len(at)} times (heard /{''.join(got)}/)")
        opens = len(want) > 5 and (not vowel(want[0])) and all((vowel(c) for c in want[1:4]))
        if opens and len(got) > 1 and (got[0] == want[0]) and (not vowel(got[1])):
            out.append(f"{word!r} loses its first vowels (heard /{''.join(got)}/)")
    return out


def word_lengths(words: list[Word]) -> list[tuple[str, bool, float, int]]:
    """(word, ends a phrase, seconds up to the next word, sounds) for each word."""
    out = []
    for k, (w, start, end, n) in enumerate(words):
        nxt = words[k + 1][1] if k + 1 < len(words) else None
        last = nxt is None or nxt - end >= PAUSE
        out.append((re.sub("[^a-z']", "", w.lower()), last, (end + 0.05 if last else nxt) - start, n))
    return out


def rushed_words(words: list[Word], usual: dict[str, list]) -> list[str]:
    """``usual``: "word" (inside a phrase) or "word." (ending one) -> [its usual seconds, takes it was measured in]."""
    out = []
    for w, last, sec, n in word_lengths(words):
        norm, takes = usual.get(w + ("." if last else ""), (0.0, 0))
        if n >= MIN_SOUNDS and takes >= MIN_TAKES and sec < RUSHED * norm:
            out.append(f"{w!r} is rushed ({sec:.2f} s, usually {norm:.2f} s)")
    return out


#: a name made of a figure's letters: ABCD, PQRS, AB
_NAME = re.compile("\\b(?!LED\\b|NCERT\\b|LMS\\b)[A-Z]{2,5}\\b")


def letters_apart(text: str) -> str:
    """ "the kite ABCD" as it is said, "the kite A B C D": for the sound checks, whose reference reads ABCD as one word."""
    return _NAME.sub(lambda m: " ".join(m.group()), text)


#: s of silence between a letter name and its "is" or "are"
HOLE = 0.1
#: s of silence inside "Let us", when its t is said hard
HARD_STOP = 0.025


def open_joins(text: str, timed: list[Word], level: list[float], step: float = 0.005) -> list[tuple[float, str, float]]:
    """Two words that belong together and are said apart ("C | is", "Let | us"): [(seconds, words, where)]."""
    tokens = [t for t in letters_apart(text).split() if re.search("\\w", t)]
    bare = lambda t: re.sub("[^\\w']", "", t).lower()
    out, j = ([], 0)
    for (a, s0, e0, _), (b, s1, *_) in zip(timed, timed[1:]):
        while j < len(tokens) and bare(tokens[j]) != bare(a):
            j += 1
        comma = j < len(tokens) and re.search("[,.?!;:]\\W*$", tokens[j])
        j += 1
        letter = len(a) == 1 and a.isupper() and (b.lower() in ("is", "are"))
        let_us = (a.lower(), b.lower()) == ("let", "us")
        if comma or not (letter or let_us):
            continue
        quiet, least = (-55, HOLE) if letter else (-50, HARD_STOP)
        best = run = end = 0
        for k in range(int((s0 + e0) / 2 / step), min(int((s1 + 0.1) / step), len(level))):
            run = run + 1 if level[k] < quiet else 0
            if run > best:
                best, end = (run, k + 1)
        if best * step >= least - 1e-09:
            out.append((round(best * step, 3), f"{a} {b}", round(end * step, 2)))
    return sorted(out, reverse=True)


#: one whole sound lost, added or changed
ODD = 1.0


def word_sounds(heard: list[Sound], timed: list[Word]) -> list[tuple[str, str]]:
    """(word, the sounds the model wrote between its start and its end)."""
    return [(w, " ".join((p for p, t in heard if start - 0.001 <= t < end))) for w, start, end, _ in timed]


def _plain(sounds: str) -> list[str]:
    """One character a sound; length, stress and the glide that joins two vowels left out."""
    out: list[str] = []
    bare = [c for c in sounds if c not in " ːˈˌ̩̃ʲ"]
    for i, c in enumerate(bare):
        joins = {"w": "ʊu", "j": "ɪi"}.get(c)
        if joins and out and (out[-1] in joins) and (i + 1 < len(bare)) and (bare[i + 1] in _VOWELS):
            continue
        if c == "ɹ" and out and (out[-1] in _VOWELS) or (c == "ʊ" and out and (out[-1] == "o")):
            continue
        out.append({"ɚ": "ə", "ɝ": "ə"}.get(c, c))
    return out


def sound_distance(want: str, got: str) -> float:
    """How far apart two words sound: 1 for a sound lost, added or changed, 0.25 for a near one."""
    a, b = (_plain(want), _plain(got))

    def change(x: str, y: str) -> float:
        if x == y:
            return 0.0
        return 0.25 if twins(x, y) or (x in _VOWELS and y in _VOWELS) else 1.0

    def far(b: list[str]) -> float:
        row = [float(j) for j in range(len(b) + 1)]
        for i, x in enumerate(a, 1):
            new = [float(i)]
            for j, y in enumerate(b, 1):
                new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + change(x, y)))
            row = new
        return row[-1]

    cuts = [(b, 0.0)]
    if len(b) > 1 and b[0] not in _VOWELS:
        cuts.append((b[1:], 0.25))
    if len(b) > 1 and b[-1] not in _VOWELS:
        cuts.append((b[:-1], 0.25))
    return min((far(c) + cost for c, cost in cuts))


def odd_words(words, said: list[tuple[str, str]], known: dict[str, list[str]]) -> list[tuple[float, str, str, str]]:
    """(distance, word, sounds wanted, sounds heard) of each word unlike its own sounds and unlike every form in
    ``known``, the strangest first. For a reader's list, not a verdict."""
    want = {w: "".join(ph) for w, ph in words}
    out = []
    for w, got in said:
        d = min(sound_distance(f, got) for f in [want.get(w, ""), *known.get(w.lower(), [])])
        if d >= ODD:
            out.append((round(d, 2), w, want.get(w, ""), got.replace(" ", "")))
    return sorted(out, reverse=True)


# ── the names of points and figures ───────────────────────────────────────────────────────────────────────────
#: s a letter name, the line's mean
LETTER_MIN = 0.2
#: with fewer, one letter's time varies too much
MIN_LETTERS = 3
#: dBFS
AUDIBLE = -45.0
#: "AB", "PQRS", or one capital letter that names a point
_NAMES = re.compile("\\b(?!LED\\b|NCERT\\b|LMS\\b|CBSE\\b)[A-Z]{2,5}\\b|(?<![.?!] )(?<!^)\\bA\\b|\\b[B-HJ-Z]\\b")
_SPACED = re.compile("\\b[A-Z](?: [A-Z]\\b)+")


def joined(text: str) -> str:
    """ "the angle R O D" as it is read: "the angle ROD"."""
    return _SPACED.sub(lambda m: m.group().replace(" ", ""), text)


#: the vowel each letter's name is made of, as the phoneme model writes it
_VOWEL = {
    c: v
    for v, cs in {
        "i": "BCDEGPTV",
        "e": "AHJK",
        "ɛ": "FLMNSX",
        "aɪ": "IY",
        "o": "O",
        "u": "QU",
        "ɑ": "R",
        "ʌ": "W",
    }.items()
    for c in cs
}


def names_in(text: str) -> list[str]:
    """The letters a line names, in order: "the side AB at O" gives A, B, O."""
    return [c for m in _NAMES.finditer(joined(" ".join(text.split()))) for c in m.group()]


def lost_letters(text: str, spoken: list[tuple[str, str]]) -> list[str]:
    """A letter name with none of its own vowel in what the model heard."""
    if not names_in(text) or not any((got for _, got in spoken)):
        return []
    lost = [w for w, got in spoken if _VOWEL.get(w) and _VOWEL[w] not in got and (not (w == "A" and got in ("ɐ", "ə")))]
    return [f"the letter {w} is not heard" for w in lost]


def letter_count(text: str) -> int:
    """How many letter names the line says."""
    return sum((len(m.group()) for m in _NAMES.finditer(joined(" ".join(text.split())))))


def letter_seconds(
    timed: list[tuple[str, float, float, int]], level: list[float], step: float = 0.005
) -> list[tuple[str, float]]:
    """(letter, seconds from its start to the start of what comes next) for each letter name of a take."""
    last = max((k for k, x in enumerate(level) if x > AUDIBLE), default=0) * step
    nexts = [t[1] for t in timed[1:]] + [last]
    return [(w, round(n - s, 3)) for (w, s, *_), n in zip(timed, nexts) if len(w) == 1 and w.isupper()]


def rushed_letters(text: str, timed, level) -> list[str]:
    """One problem when the letter names of a line go by too fast to follow."""
    if letter_count(text) < MIN_LETTERS:
        return []
    got = [s for _, s in letter_seconds(timed, level)]
    mean = sum(got) / len(got) if got else 1.0
    return (
        [f"letter names are rushed ({mean:.2f} s a letter, at least {LETTER_MIN:.2f} s)"] if mean < LETTER_MIN else []
    )
