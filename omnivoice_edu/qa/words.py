"""Whisper's text against the words of the line. Whisper writes digits, symbols and its own spelling, so both sides are
brought to the words a listener hears before they are compared (English and Hindi)."""

from __future__ import annotations

import difflib
import re

from num2words import num2words

from ..text import preprocess_text_for_tts
from .lexicon import BOOK_NAMES, HEARD_FOR, SAME_SOUND


def _num_words(tok: str) -> list[str]:
    """A number token as words; "12th" is "twelfth"."""
    try:
        if tok[-2:] in ("st", "nd", "rd", "th"):
            return re.findall("[a-z]+", num2words(int(tok[:-2]), to="ordinal").lower())
        return re.findall("[a-z]+", num2words(float(tok) if "." in tok else int(tok)).lower())
    except (ValueError, OverflowError):
        return [tok]


#: British spellings no rule below covers, as (start or part of a word, the American one)
_SPELLINGS = [
    (re.compile(british), american)
    for british, american in (
        (r"^grey", "gray"),
        (r"sulph", "sulf"),
        (r"haem", "hem"),
        (r"anaem", "anem"),
        (r"^oes", "es"),
        (r"^faec", "fec"),
        (r"^foet", "fet"),
        (r"^plough", "plow"),
        (r"^tyre", "tire"),
        (r"^programme(?=s?$)", "program"),
        (r"^(cata|ana|dia)logue", r"\1log"),
        (r"^(lic|def|off|pret)ence", r"\1ense"),
        (r"^(fi|cali|sa)bre", r"\1ber"),
        (
            r"^(travel|label|model|cancel|signal|fuel|tunnel|channel|level|spiral|equal|total|marvel|dial)l(?=ed$|ing$|ers?$)",
            r"\1",
        ),
        (r"^jewellery", "jewelry"),
        (r"^judgement", "judgment"),
        (r"^sceptic", "skeptic"),
    )
]


def _us(word: str) -> str:
    """British spelling as Whisper writes it (organise, colour, metre)."""
    for british, american in _SPELLINGS:
        word = british.sub(american, word)
    if word.startswith("practis"):
        return "practic" + word[7:]
    word = re.sub("(?<=[a-z]{3})is(e|es|ed|er|ers|ing|ation|ations)$", "iz\\1", word)
    word = re.sub("(?<=[a-z]{3})ys(e|es|ed|ing)$", "yz\\1", word)
    word = re.sub("(?<=[a-z]{2})tre(s)?$", "ter\\1", word)
    return re.sub("(?<=[a-z]{3})our(s|ed|ing|ite|able)?$", "or\\1", word)


#: units the voice says in full and Whisper writes short
_UNIT_SHORT = {"cm": "centimeter", "mm": "millimeter", "km": "kilometer", "kg": "kilogram", "ml": "milliliter"}
_UNIT_WORDS = set(_UNIT_SHORT.values()) | {"meter", "gram", "liter"}
#: "a hundred" is heard as "100", which reads back as "one hundred"
_A_BIG = {"hundred", "thousand", "million", "billion", "lakh", "crore"}


def _unit(word: str) -> str:
    """A unit in full, and in the singular."""
    word = _UNIT_SHORT.get(word, word)
    return word[:-1] if word.endswith("s") and word[:-1] in _UNIT_WORDS else word


_HI_FOLD = str.maketrans(
    {"़": None, "ँ": "ं", "\u200c": None, "\u200d": None, **{chr(2406 + i): str(i) for i in range(10)}}
)
#: spellings Whisper swaps because they sound the same
_HI_SOUND = [
    (re.compile("ई"), "इ"),
    (re.compile("ी"), "ि"),
    (re.compile("ऊ"), "उ"),
    (re.compile("ॉ"), "ो"),
    (re.compile("ू"), "ु"),
    (re.compile("ज्ञ"), "ग्य"),
    (re.compile("ष"), "श"),
    (re.compile("ः"), ""),
    (re.compile("[ङञणनम]्(?=[क-ह])"), "ं"),
]
_HI_UNITS = "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे".split()
#: other spellings in print
_HI_ALSO = {
    "छः": 6,
    "छे": 6,
    "चवालीस": 44,
    "उन्तालीस": 39,
    "इक्कावन": 51,
    "पचानवे": 95,
    "निन्यानबे": 99,
    "उन्यासी": 79,
    "नवासी": 89,
    "तिरेपन": 53,
    "सरसठ": 67,
}
_HI_BIG = {"सौ": 100, "हज़ार": 1000, "लाख": 100000, "करोड़": 10000000}


def _hi_fold(word: str) -> str:
    """Hindi spellings that sound the same, folded together."""
    word = word.translate(_HI_FOLD)
    for pat, to in _HI_SOUND:
        word = pat.sub(to, word)
    return word


_HI_NUM = {_hi_fold(w): i for i, w in enumerate(_HI_UNITS)} | {_hi_fold(w): v for w, v in _HI_ALSO.items()}
_HI_MULT = {_hi_fold(w): v for w, v in _HI_BIG.items()}
_HI_POINT = _hi_fold("दशमलव")


def _hi_numbers(words: list[str]) -> list[str]:
    """Hindi number words as digits, since Whisper writes small numbers in words and large ones in digits."""
    out, i = ([], 0)
    while i < len(words):
        if words[i] not in _HI_NUM and words[i] not in _HI_MULT:
            out.append(words[i])
            i += 1
            continue
        total = cur = 0
        seen = False
        while i < len(words) and (words[i] in _HI_NUM or words[i] in _HI_MULT):
            w = words[i]
            if w in _HI_NUM:
                if seen and cur and cur % 100:
                    break
                cur += _HI_NUM[w]
                seen = True
            elif _HI_MULT[w] == 100:
                cur = (cur or 1) * 100
            else:
                total += (cur or 1) * _HI_MULT[w]
                cur = 0
            i += 1
        text = str(total + cur)
        if i + 1 < len(words) and words[i] == _HI_POINT and (words[i + 1] in _HI_NUM):
            i += 1
            text += "."
            while i < len(words) and words[i] in _HI_NUM and (_HI_NUM[words[i]] < 10):
                text += str(_HI_NUM[words[i]])
                i += 1
        out.append(text)
    return out


def norm_hi(text: str) -> list[str]:
    """Hindi words as they are compared."""
    words = re.findall("[\\u0900-\\u0963\\u0970-\\u097f]+|[a-z]+|\\d+(?:\\.\\d+)?", _hi_fold(text.lower()))
    return _hi_numbers(words)


def _indian_words(n: int) -> str:
    """A number in lakh and crore."""
    return num2words(n, lang="en_IN")


def plain_numbers(text: str) -> str:
    """Numbers without their commas, as espeak-ng needs them: "3,500" is "3500", "1,00,000" is "one lakh"."""

    def say(m: re.Match) -> str:
        n = int(m.group(0).replace(",", ""))
        return _indian_words(n).replace(",", "") if re.search(r",\d\d,", m.group(0)) else str(n)

    return re.sub(r"(?<![\d,.])\d{1,3}(?:,\d{2,3})*,\d{3}(?![\d,]*\d)", say, text)


def _plural(word: str) -> str:
    """A number word made plural: six, sixes."""
    if word.endswith("x"):
        return word + "es"
    if word.endswith("y"):
        return word[:-1] + "ies"
    return word + "s"


def norm(text: str, lang: str = "en") -> list[str]:
    """The words of a text as a listener hears them."""
    if lang == "hi":
        return norm_hi(text)
    text = text.lower()
    for pattern, name in BOOK_NAMES:
        text = pattern.sub(name, text)
    text = (
        text.lower()
        .replace("%", " percent ")
        .replace("&", " and ")
        .replace(".com", " dot com")
        .replace("'", "")
        .replace("’", "")
    )
    text = re.sub(
        "(?<!\\d)(?<!\\d,)\\d{1,2}(?:,\\d{1,2})+,\\d{3}(?!\\d|,\\d)",
        lambda m: (
            " "
            + _indian_words(
                int(
                    "".join(
                        (
                            g if i in (0, m.group(0).count(",")) else g.zfill(2)
                            for i, g in enumerate(m.group(0).split(","))
                        )
                    )
                )
            )
            + " "
        ),
        text,
    )
    text = re.sub("(?<=\\d),(?=\\d)", "", text)
    text = re.sub("(?<![\\d.])\\d{1,3}(?: \\d{3})+\\b", lambda m: m.group(0).replace(" ", ""), text)
    text = re.sub("(?<=\\d)\\s*[x×]\\s*(?=\\d)", " times ", text)
    out = []
    for t in re.findall("[a-z]+|\\d+(?:st|nd|rd|th)\\b|\\d+s\\b|\\d+(?:\\.\\d+)?", text):
        if t[0].isdigit() and t.endswith("s"):
            words = _num_words(t[:-1])
            out += words[:-1] + [_plural(words[-1])]
            continue
        out += _num_words(t) if t[0].isdigit() else [_unit(SAME_SOUND.get(_us(t), _us(t)))]
    out = ["one" if w == "a" and i + 1 < len(out) and (out[i + 1] in _A_BIG) else w for i, w in enumerate(out)]
    return [
        w
        for i, w in enumerate(out)
        if not (w == "and" and 0 < i < len(out) - 1 and (out[i - 1] in _AND_AFTER) and (out[i + 1] in _SMALL_NUMBER))
    ]


_AND_AFTER = {"hundred", "thousand", "million", "lakh", "crore"}
_SMALL_NUMBER = set(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety".split()
)
#: a code said one character at a time ("three eight zero", "B R J") comes back as one token
_CODE_TOKEN = re.compile(
    "(?<![\\w,.])(?:(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\\d)[A-Z0-9]{2,}|[A-Z]{3,}|\\d{3,})(?![\\w,]|\\.\\d)"
)


def _spelled(heard: str) -> str:
    """Codes read character by character."""
    return _CODE_TOKEN.sub(lambda m: " " + " ".join(m.group(0)) + " ", heard)


#: a year said the year way comes back as four digits
_YEAR_TOKEN = re.compile("(?<![\\w,.])(1[1-9]\\d\\d|20\\d\\d)(?!\\w|[,.]\\d)")


def _as_years(heard: str) -> str:
    """Four-digit tokens read as years."""
    return _YEAR_TOKEN.sub(lambda m: " " + num2words(int(m.group(1)), to="year") + " ", heard)


#: letter names run together, or a range said with "to" and written with a hyphen
_RANGE = re.compile("(?<![\\w-])([A-Z]{1,3}|\\d+)-([A-Z]{1,3}|\\d+)(?![\\w-])")


def _letters(heard: str) -> str:
    """Letter names and ranges read as said."""
    out = _RANGE.sub("\\1 to \\2", heard)
    out = re.sub("(?<![\\w'])([A-Z])\\1\\1(?![\\w'])", "triple \\1", out)
    out = re.sub("(?<![\\w'])([A-Z])\\1(?![\\w'])", "double \\1", out)
    return re.sub("(?<![\\w'])([A-Z])([A-Z])(?![\\w'])", "\\1 \\2", out)


#: units and signs Whisper writes short after a number; "5 m" is "five metres" or "five m", so this is one reading of two
_SHORT = [
    (r"°\s*C\b", " degrees Celsius"),
    (r"°\s*F\b", " degrees Fahrenheit"),
    (r"°", " degrees"),
    (r"(?<=\d)\s*km\s*/\s*h(?:r)?\b", " kilometers per hour"),
    (r"(?<=\d)\s*m\s*/\s*s(?:\^?2|²)", " meters per second squared"),
    (r"(?<=\d)\s*m\s*/\s*s\b", " meters per second"),
    (r"(?<=\d)\s*([ckm]?m)(?:²|\^2)", r" square \1"),
    (r"(?<=\d)\s*([ckm]?m)(?:³|\^3)", r" cubic \1"),
    (r"²|\^2\b", " squared"),
    (r"³|\^3\b", " cubed"),
    (r"(?<=\d)\s*mA\b", " milliamperes"),
    (r"(?<=\d)\s*min\b", " minutes"),
    (r"(?<=\d)\s*hrs?\b", " hours"),
    (r"(?:₹|\bRs\.?)\s*([\d,.]*\d)", r"\1 rupees"),
    (r"(?<=\d)\s*:\s*(?=\d)", " to "),
    (r"(?<=[\w)])\s*=\s*(?=[\w(-])", " equals "),
    (r"(?<=[\w)])\s*\+\s*(?=[\w(])", " plus "),
    (r"(?<=[\w)])\s*÷\s*(?=[\w(])", " divided by "),
    (r"(?<=[\w)])\s+[-−–]\s*(?=[\w(])", " minus "),
    (r"(?:(?<=\s)|^)[-−](?=\d)", "minus "),
]
_LETTER_UNIT = {
    "g": "grams", "m": "meters", "l": "liters", "L": "liters", "V": "volts", "A": "amperes", "W": "watts",
    "N": "newtons", "J": "joules", "K": "kelvin", "s": "seconds", "h": "hours", "Ω": "ohms", "Hz": "hertz", "Pa": "pascals",
}  # fmt: skip
_PARTS = {2: "half", 4: "quarter"}


def _signs(heard: str) -> str:
    """Units and signs as the words a voice says for them."""
    for short, said in _SHORT:
        heard = re.sub(short, said, heard)
    return re.sub(
        r"(?<=\d)\s*(" + "|".join(sorted(_LETTER_UNIT, key=len, reverse=True)) + r")(?![\w'])",
        lambda m: " " + _LETTER_UNIT[m.group(1)],
        heard,
    )


def _fractions(heard: str, quarter: bool = False) -> str:
    """ "3/4" as "three fourths", or as "three quarters"."""

    def say(m: re.Match) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        if b < 2:
            return m.group(0)
        part = _PARTS[b] if b == 2 or (quarter and b == 4) else num2words(b, to="ordinal")
        return f"{num2words(a)} {part if a == 1 else 'halves' if b == 2 else part + 's'}"

    return re.sub(r"(?<![\d/])(\d{1,2})\s*/\s*(\d{1,3})(?![\d/])", say, heard)


def _readings(heard: str) -> list[str]:
    """Every way of saying what Whisper wrote."""
    signs = _signs(heard)
    return [
        _spelled(heard),
        _as_years(heard),
        _letters(heard),
        signs,
        _fractions(signs),
        _fractions(signs, quarter=True),
        re.sub(r"\b(one|1) half\b", "half", _fractions(signs)),
        re.sub(r"(?<=\d)\s*/\s*(?=\d)", " by ", signs),
        preprocess_text_for_tts(heard),
    ]


def best_reading(said: str, heard: str, lang: str = "en") -> str:
    """The reading of ``heard`` that counts: as written, or with its codes, years, letter names, units, signs and
    fractions read as they were said. A reading can only make a right take pass: a wrong number stays wrong in all."""
    want = norm(said, lang)

    def key(reading: str) -> tuple:
        s = _score(said, reading, lang)
        return s[0], -s[1], norm(reading, lang) == want

    best, out = key(heard), heard
    if lang == "en" and best < (1.0, 0, True):
        for reading in _readings(heard):
            if reading != heard and key(reading) > best:
                best, out = key(reading), reading
    return out


def score(said: str, heard: str, lang: str = "en") -> tuple[float, int]:
    """(match ratio, stray words) of what was heard against what should be said."""
    heard = re.sub(
        "\\b(" + "|".join(HEARD_FOR) + ")\\b", lambda m: HEARD_FOR[m.group(0).lower()], heard, flags=re.IGNORECASE
    )
    return _score(said, best_reading(said, heard, lang), lang)


def _score(said: str, heard: str, lang: str = "en") -> tuple[float, int]:
    """``score`` for one reading."""
    a, b = (norm(said, lang), norm(heard, lang))
    if "".join(a) == "".join(b):
        return (1.0, 0)
    sm = difflib.SequenceMatcher(None, a, b)
    for op, i1, i2, j1, j2 in reversed(sm.get_opcodes()):  # "rain fall" and "rainfall" sound the same
        if op == "replace" and "".join(a[i1:i2]) == "".join(b[j1:j2]):
            b[j1:j2] = a[i1:i2]
    sm = difflib.SequenceMatcher(None, a, b)
    stray = sum((j2 - j1 for op, i1, i2, j1, j2 in sm.get_opcodes() if op in ("insert",)))
    return (round(sm.ratio(), 3), stray)
