"""The sounds a take makes, against the sounds its text should make (English).

Whisper writes the word it expects, so a mispronounced word often passes it. The phoneme model writes the sounds.
espeak-ng gives the sounds the text should make, in the same alphabet. Accents and fast speech change vowels and drop
soft consonants, so mostly the consonants are compared, and only a change a listener hears as a wrong word counts.

Every function here is pure except ``expected`` and ``stressed``, which run espeak-ng.
"""

from __future__ import annotations

import difflib
import re
import subprocess

ESPEAK = ["espeak-ng", "-q", "--ipa=3", "-v", "en-us"]
#: vowels, length marks and diacritics: not part of a word's consonants
_NOT_CONSONANT = set("aeiouæɐɑɒɔəɚɛɜɝɞɪʊʌɨʉɵøœyᵻɯɤäː:̩̃ʲ^.'\"")
#: one consonant heard as the other is not a wrong word
_TWINS = [
    {"s", "z"},
    {"t", "d", "ɾ", "ʔ"},
    {"θ", "ð"},
    {"k", "ɡ"},
    {"p", "b"},
    {"f", "v"},
    {"ʃ", "ʒ"},
    {"n", "ŋ"},
    {"ɹ", "r", "ɾ"},
    {"l", "ɫ"},
    {"d", "ð"},
    {"t", "θ"},
    {"s", "ʃ"},
    {"ɹ", "ʒ"},
]
#: heard inside a word without changing it (a glide between vowels, a stop after "ng")
_LINK = {"j", "w", "ʔ", "h", "k", "ɡ", "t", "d", "ɾ"}
#: runs on from the end of a word into a next word that starts with a vowel ("double A" heard "dubble-lay")
_CARRY = {"l", "n", "m"}


def skeleton(tokens: list[str]) -> list[str]:
    """The consonants of phoneme tokens, one character each. An r after a vowel is the vowel's colour: left out."""
    out, after_vowel = ([], False)
    for ch in (ch for tok in tokens for ch in tok if not ch.isspace()):
        if ch in _NOT_CONSONANT:
            after_vowel = True
            continue
        if not (ch == "ɹ" and after_vowel):
            out.append(ch)
        after_vowel = False
    return out


def twins(a: str, b: str) -> bool:
    """Two consonants near enough that a listener hears the same word."""
    return a == b or any((a in s and b in s for s in _TWINS))


def split_ipa(word: str) -> list[str]:
    """One espeak word as characters, stress marks and ties removed."""
    return list(re.sub("[ˈˌ\u200d_-]", "", word))


def words_of(text: str) -> list[str]:
    """The text's words as espeak reads them one by one ("twenty-five" is two)."""
    return re.findall("[A-Za-z']+|\\d+", text)


def expected(text: str) -> list[tuple[str, list[str]]]:
    """[(word, its sounds)]: espeak reads each word on its own line, so each word keeps its own sounds."""
    words = words_of(text)
    out = subprocess.run(ESPEAK, input="\n".join(words), capture_output=True, text=True, check=True).stdout
    sounds = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(sounds) != len(words):
        return [(text, split_ipa("".join(sounds)))]
    return [(w, split_ipa(s)) for w, s in zip(words, sounds)]


def _bare_word_at(words, want, i1: int, added: list[str]):
    """(word index, sounds) when consonants heard at ``want[i1]`` belong to a word without a consonant ("or" said "of")."""
    extra = [c for c in added if c not in _LINK and c not in ("ɹ", "r")]
    if not extra:
        return None
    places = {i1}
    if len(set(extra)) == 1:
        c = extra[0]
        i = i1
        while i < len(want) and want[i][1] == c:
            i += 1
            places.add(i)
        i = i1
        while i > 0 and want[i - 1][1] == c:
            i -= 1
            places.add(i)
    for i in sorted(places):
        if 0 < i < len(want) and want[i - 1][0] != want[i][0]:
            bare = [w for w in range(want[i - 1][0] + 1, want[i][0]) if not skeleton(words[w][1])]
            if bare:
                if bare[0] == want[i - 1][0] + 1 and set(extra) == {want[i - 1][1]} and (want[i - 1][1] in _CARRY):
                    continue
                return (bare[-1], extra)
    return None


def problems(words: list[tuple[str, list[str]]], heard: list[str]) -> list[str]:
    """What a listener hears as a wrong word: a consonant added, changed or lost inside a word, or a word started twice."""
    want = [(i, c) for i, (_, ph) in enumerate(words) for c in skeleton(ph)]
    got = skeleton(heard)
    bad: dict[int, list[str]] = {}
    sm = difflib.SequenceMatcher(None, [c for _, c in want], got, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            at_bare = _bare_word_at(words, want, i1, got[j1:j2])
            if at_bare is not None:
                bad.setdefault(at_bare[0], []).append(f"added {' '.join(at_bare[1])}")
            elif 0 < i1 < len(want) and want[i1 - 1][0] == want[i1][0]:
                near = (want[i1 - 1][1], want[i1][1])
                extra = [c for c in got[j1:j2] if c not in _LINK and (not any((twins(c, n) for n in near)))]
                if set(words[want[i1][0]][1]) & {"ɹ", "ɚ", "ɝ"}:
                    extra = [c for c in extra if c != "ɹ"]
                if extra:
                    bad.setdefault(want[i1][0], []).append(f"added {' '.join(got[j1:j2])}")
        elif op == "delete":
            per_word: dict[int, list[str]] = {}
            for w, c in want[i1:i2]:
                per_word.setdefault(w, []).append(c)
            for w, cs in per_word.items():
                if len(cs) >= 2:
                    bad.setdefault(w, []).append(f"lost {' '.join(cs)}")
        else:
            a, b = (want[i1:i2], got[j1:j2])
            if len({w for w, _ in a}) > 1:
                continue
            rest = [c for c in b]
            for _, c in a:
                m = next((x for x in rest if twins(c, x)), None)
                if m is not None:
                    rest.remove(m)
            wrong = [c for c in rest if c not in _LINK]
            if wrong:
                bad.setdefault(a[0][0], []).append(f"{' '.join((c for _, c in a))} heard as {' '.join(b)}")
    out = []
    for i, what in sorted(bad.items()):
        w, ph = words[i]
        out.append(f"{w!r} /{''.join(ph)}/: {'; '.join(what)}")
    return out + restarts(words, heard)


#: heard between two vowels: no restart can be told from it
_GLIDES = {"w", "j", "h", "ʔ"}


def shape(tokens: list[str]) -> str:
    """Sounds as consonants and ``V`` (one for each run of vowels), for finding a syllable said twice."""
    out, after_vowel = ([], False)
    for ch in (ch for tok in tokens for ch in tok if not ch.isspace()):
        if ch in _NOT_CONSONANT:
            if ch in "ː:̩̃ʲ^.'\"":
                continue
            if not after_vowel:
                out.append("V")
            after_vowel = True
            continue
        if ch == "ɹ" and after_vowel:
            continue
        out.append(ch)
        after_vowel = False
    return "".join(out)


def _sz(shape_: str) -> str:
    """s and z as one sound: espeak and the voice differ on them ("uses")."""
    return shape_.replace("s", "z")


def restarts(words: list[tuple[str, list[str]]], heard: list[str]) -> list[str]:
    """A word started, broken off and started again: its first syllable is heard twice more often than the text has it."""
    want = shape([c for _, ph in words for c in ph])
    clipped = "".join((shape(ph)[:-1] if shape(ph)[-1:] not in ("V", "") else shape(ph) for _, ph in words))
    got = shape(heard)
    out, seen = ([], set())
    for w, ph in words:
        s = shape(ph)
        if "V" not in s or s.startswith("V") or s[0] in _GLIDES:
            continue
        onset = s[: s.index("V") + 1]
        if onset in seen:
            continue
        seen.add(onset)
        twice = onset * 2
        if got.count(twice) > max(want.count(twice), clipped.count(twice)) and _sz(got).count(_sz(twice)) > max(
            _sz(want).count(_sz(twice)), _sz(clipped).count(_sz(twice))
        ):
            out.append(f"{w!r} /{''.join(ph)}/: started twice (heard {onset[:-1]}-vowel {onset[:-1]}-vowel)")
    return out


_VOWELS = "aeiouæɐɑɒɔəɚɛɜɝɞɪʊʌɨʉɵøœyᵻɯɤ"
#: twins ``problems`` forgives; with the word's long vowel lost too, the word is wrong
_SOFT_TWINS = [{"f", "v"}, {"p", "b"}, {"k", "ɡ"}, {"ʃ", "ʒ"}, {"θ", "ð"}]


def _units(ipa: str) -> list[tuple[str, bool]]:
    """Sounds in order as (sound, stressed): a run of vowels is one sound, and a stress mark starts a new one."""
    out: list[tuple[str, bool]] = []
    stress = joined = False
    for ch in ipa:
        if ch == "ˈ":
            stress, joined = (True, False)
        elif ch in _VOWELS:
            if joined:
                out[-1] = (out[-1][0] + ch, out[-1][1])
            else:
                out.append((ch, stress))
            stress, joined = (False, True)
        elif ch not in _NOT_CONSONANT and ch not in "ˌ\u200d_- ":
            out.append((ch, False))
            joined = False
    return out


def stressed(text: str) -> list[tuple[str, str]]:
    """[(word, espeak's sounds with the stress marks)]."""
    words = words_of(text)

    def say(x: str) -> list[str]:
        out = subprocess.run(ESPEAK, input=x, capture_output=True, text=True, check=True).stdout
        return [ln.strip() for ln in out.splitlines() if ln.strip()]

    sounds = say("\n".join(words))
    return list(zip(words, sounds if len(sounds) == len(words) else ["".join(say(w)) for w in words]))


def slurred(words: list[tuple[str, str]], heard: list[str]) -> list[str]:
    """A word whose stressed long vowel is heard short and whose consonant is heard as its twin ("graf-i-ti-shnal")."""
    units = [_units(ipa) for _, ipa in words]
    want = [(i, s, st) for i, us in enumerate(units) for s, st in us]
    got = [s for s, _ in _units("".join(heard))]
    kind = lambda s: "V" if s[0] in _VOWELS else s
    lost: dict[int, str] = {}
    twin: dict[int, str] = {}
    sm = difflib.SequenceMatcher(None, [kind(s) for _, s, _ in want], [kind(s) for s in got], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op not in ("equal", "replace") or i2 - i1 != j2 - j1:
            continue
        for (w, a, st), b in zip(want[i1:i2], got[j1:j2]):
            if kind(a) == "V" == kind(b):
                if st and len(a) == 2 and (len(b) == 1) and (a[0] != b):
                    lost[w] = f"/{a}/ heard as /{b}/"
            elif a != b and any(({a, b} == s for s in _SOFT_TWINS)):
                twin[w] = f"{a} heard as {b}"
    return [f"{words[w][0]!r} slurred: {what}; {twin[w]}" for w, what in sorted(lost.items()) if w in twin]


def popped(words: list[tuple[str, str]], heard: list[str]) -> list[str]:
    """A soft sound said hard: /ʃ/ inside a word heard as /tʃ/ ("frik-chun"), or /ʒ/ as /dʒ/."""
    want = [(i, s) for i, (_, ipa) in enumerate(words) for s, _ in _units(ipa)]
    got = [s for s, _ in _units("".join(heard))]
    kind = lambda s: "V" if s[0] in _VOWELS else s
    w, g = ([kind(s) for _, s in want], [kind(s) for s in got])
    bad: list[tuple[int, str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, w, g, autojunk=False).get_opcodes():
        if op == "insert" and 0 < i1 < len(w) and (hard := {"ʃ": "t", "ʒ": "d"}.get(w[i1])):
            before = w[i1 - 1]
            if (
                g[j1:j2] == [hard]
                and g[j2 : j2 + 1] == [w[i1]]
                and (before not in ("n", hard))
                and (want[i1][0] == want[i1 - 1][0])
            ):
                bad.append((want[i1][0], f"/{w[i1]}/ heard as /{hard}{w[i1]}/"))
    return [f"{words[i][0]!r} popped: {what}" for i, what in bad]


def held(text: str, sounds: list[tuple[str, float]]) -> tuple[float, float, str]:
    """The longest a consonant is held inside a phrase ("izzz false"): (seconds, where, "z>f"). It ranks takes, it fails none."""
    marks = len(re.findall("[,.:;?!](?=\\s)", text))
    gaps = [
        (round(t2 - t1, 2), round(t1, 2), f"{a}>{b}")
        for (a, t1), (b, t2) in zip(sounds, sounds[1:])
        if a[0] not in _VOWELS
    ]
    return (sorted(gaps, reverse=True)[marks:] or [(0.0, 0.0, "")])[0]
