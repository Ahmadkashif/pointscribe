"""The 361 standard acupuncture points: code, pinyin name, and how they are said.

What it is: lexicon.csv holds a code (LR3), a name (Tai Chong) and a tier. Tier
40 is a short list of very common points, 120 a longer one, 361 all of them.
Codes are spoken as words, "liver three". Names are spoken in pinyin.

The names and codes were written for this build, then compared with the lists
of acupuncture points on English and French Wikipedia. 359 of 361 names match
both. The two that differ are spelling variants: TE18 Chi Mai (Qi Mai there)
and CV17 Dan Zhong (Shan Zhong there).

Some points share a name once the tone marks are gone. Yin Jiao is both CV7 and
GV28. A chart needs the code to tell them apart.

Why it exists in a voice agent: every specialist has a list like this one, and
it is the cheapest way to teach a recognizer new words.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

from p11_asr import PACKAGE_DIR

SIZES = (40, 120, 361)
MERIDIANS = {
    "LU": "lung", "LI": "large intestine", "ST": "stomach", "SP": "spleen", "HT": "heart",
    "SI": "small intestine", "BL": "bladder", "KI": "kidney", "PC": "pericardium", "TE": "triple burner",
    "GB": "gallbladder", "LR": "liver", "CV": "conception vessel", "GV": "governing vessel",
}
ONES = ("", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty")


class Point(NamedTuple):
    code: str
    name: str
    tier: int

    @property
    def words(self) -> str:
        return self.name.lower()

    @property
    def key(self) -> str:
        """The name with spaces ignored: Tai Chong and Taichong are the same."""
        return self.words.replace(" ", "")


def number_words(n: int) -> str:
    return ONES[n] if n < 20 else " ".join(w for w in (TENS[n // 10], ONES[n % 10]) if w)


def split_code(code: str) -> tuple[str, int]:
    letters = code.rstrip("0123456789")
    return letters, int(code[len(letters):])


def code_words(code: str) -> str:
    """LR3 -> liver three"""
    meridian, n = split_code(code)
    return f"{MERIDIANS[meridian]} {number_words(n)}"


@lru_cache(maxsize=None)
def load(size: int = 361) -> tuple[Point, ...]:
    with open(PACKAGE_DIR / "lexicon.csv") as f:
        rows = [Point(r["code"], r["name"], int(r["tier"])) for r in csv.DictReader(f)]
    return tuple(p for p in rows if p.tier <= size)


def names(size: int = 361) -> list[str]:
    """Every different name once, in lower case."""
    return sorted({p.words for p in load(size)})


def syllables(size: int = 361) -> list[str]:
    return sorted({s for name in names(size) for s in name.split()})


def shared_names(size: int = 361) -> dict[str, list[str]]:
    """Names that belong to more than one point."""
    codes = defaultdict(list)
    for p in load(size):
        codes[p.words].append(p.code)
    return {n: c for n, c in codes.items() if len(c) > 1}


@lru_cache(maxsize=1)
def by_code() -> dict[str, Point]:
    return {p.code: p for p in load()}
