"""Words that need help on their way to the voice, to espeak-ng or to Whisper.

A word every film should share belongs here. A word of one film can come with the request instead (``Lexicon``).
"""

from __future__ import annotations

import re

from ..errors import InvalidRequest
from .phonemes import expected, words_of

#: Words the voice says wrong from their spelling: the voice is sent the respelling; every check keeps the real word.
SAY_AS = {
    "nichrome": "nai-krome",
    "urapon": "oo-rah-pon",
    "urapons": "oo-rah-pons",
    "ukasar": "oo-kah-sar",
    "ukasars": "oo-kah-sars",
    "oersted": "Ersted",
}

#: Words the voice says right but espeak, the sound check's reference, reads another way. Case counts.
HEAR_AS = {
    "LED": "L E D",
    "LEDs": "L E Dees",
}

#: Sounds a word must be heard with, each time it is said ("|" parts the forms allowed). Other checks forgive these slips.
MUST_HEAR = {
    "nichrome": "n aɪ",
    "moist": "m oɪ",
    "b": "b i|b iː|b ɪ",
    "oersted": "ɜː s t|ɜ s t|ɚ s t",
}

#: Words said right that the added-syllable check miscounts, with the exact sounds that are right.
SAID_RIGHT = {
    "during": ["dʒuːɹ", "dʒjuːɹ"],
}

#: How Whisper writes a respelled word when it does not write the real one back.
HEARD_FOR = {
    "ersted": "oersted",
    "ørsted": "oersted",
}

#: Words Whisper cannot tell apart by ear; both sides are brought to one form.
SAME_SOUND = {
    "flowers": "flours",
    "flower": "flour",
    "aapaar": "apar",
    "bee": "b",
    "bees": "bs",
    "see": "c",
    "sea": "c",
    "doe": "dough",
    "aanandi": "anandi",
    "saniya": "sania",
    "poor": "pour",
    "ladu": "laddu",
    "mould": "mold",
    "moulds": "molds",
    "mouldy": "moldy",
    "basis": "bases",
    "know": "no",
    "ay": "a",
    "dee": "d",
    "ee": "e",
    "eye": "i",
    "vee": "v",
    "ex": "x",
    "zed": "z",
    "zee": "z",
    "son": "sun",
}

#: Names Whisper spells by sound.
BOOK_NAMES = (
    (re.compile("\\broxy\\b"), "roxie"),
    (re.compile("\\bs ?2\\b|\\bes ?too?\\b"), "estu"),
    (re.compile("(?<![a-z])y?[uoу]{1,2}[-\\s]?[ckк]{1,2}a[-\\s]?[sz]{1,2}(?:ar|er|ah|a)?(s?)(?![a-z])"), "ukasar\\1"),
    (
        re.compile(
            "(?<![a-z])y?[uo]{1,2}(?:-|\\s)?w?r{1,2}[aou]{1,2}h?(?:-|\\s)?p{1,2}[-\\s]?(?:[oa]|aw)n(s?)(?![a-z])"
        ),
        "urapon\\1",
    ),
    (re.compile("(?<![a-z])g[uoa]{1,2}m[uoa]{1,2}l{1,2}g[uoa]{1,2}l(?![a-z])"), "gumulgal"),
)


class Lexicon:
    """The words above, plus the ones a request brings for its own lines."""

    FIELDS = ("say_as", "hear_as", "must_hear", "same_sound")

    def __init__(self, extra: dict | None = None):
        extra = extra or {}
        unknown = sorted(set(extra) - set(self.FIELDS))
        if unknown:
            raise InvalidRequest(f"Unknown lexicon fields: {', '.join(unknown)}; allowed: {', '.join(self.FIELDS)}")
        for field, words in extra.items():
            if not isinstance(words, dict) or not all(
                isinstance(x, str) and x.strip() for kv in words.items() for x in kv
            ):
                raise InvalidRequest(f"lexicon.{field} must map words to text")
        low = lambda d: {k.lower(): v for k, v in d.items()}  # noqa: E731
        self.say_as = SAY_AS | low(extra.get("say_as", {}))
        self.hear_as = HEAR_AS | extra.get("hear_as", {})
        self.must_hear = MUST_HEAR | low(extra.get("must_hear", {}))
        self.same_sound = low(extra.get("same_sound", {}))

    def spoken(self, text: str) -> str:
        """The text as the voice is sent it: each respelled word keeps its capital first letter."""

        def sub(m: re.Match) -> str:
            new = self.say_as[m.group(0).lower()]
            return new[0].upper() + new[1:] if m.group(0)[0].isupper() else new

        return re.sub(_any(self.say_as), sub, text, flags=re.IGNORECASE)

    def reference(self, text: str) -> str:
        """The text as espeak-ng must read it to give the sounds the voice should make."""
        return re.sub(_any(self.hear_as), lambda m: self.hear_as[m.group(0)], self.spoken(text))

    def folded(self, text: str) -> str:
        """The request's own ``same_sound`` words brought to one form, for the comparison with Whisper's text."""
        if not self.same_sound:
            return text
        return re.sub(_any(self.same_sound), lambda m: self.same_sound[m.group(0).lower()], text, flags=re.IGNORECASE)

    def sounds(self, text: str) -> list[tuple[str, list[str]]]:
        """``phonemes.expected`` with each respelled word one word again."""
        said = expected(self.reference(text))
        if self.reference(text) == text:
            return said
        out, i = [], 0
        for w in words_of(text):
            as_ = self.say_as.get(w.lower()) or self.hear_as.get(w)
            n = len(words_of(as_)) if as_ else 1
            out.append((w, [t for _, ph in said[i : i + n] for t in ph]))
            i += n
        return out if i == len(said) else said

    def not_heard(self, text: str, heard: list[str]) -> list[str]:
        """The ``must_hear`` words of the line that were not heard with their sounds."""
        said = " " + " ".join(heard) + " "
        out = []
        for word, forms in self.must_hear.items():
            n = len(re.findall(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE))
            if n and sum(said.count(f" {f} ") for f in forms.split("|")) < n:
                out.append(f"{word!r} not heard with /{forms.split('|')[0].replace(' ', '')}/")
        return out


def _any(words: dict) -> str:
    # not \b: a Hindi vowel sign at the end of a word is no letter to it
    return r"(?<![\w\u0900-\u097f])(" + "|".join(map(re.escape, words)) + r")(?![\w\u0900-\u097f])"
