"""Find point names in a transcript, and score them on their own.

What it is: a small scanner over words. A name counts when its syllables
appear in order, whether written "tai chong" or "taichong". A code counts when
its meridian and number are both there. "Tie chong" is not Tai Chong: a chart
search would not find it.

Three numbers come out:
- recall: spoken points that were written correctly.
- wrong point: a spoken point came out as a different real point. This is
  the dangerous one, because nothing looks wrong.
- false alarm: a point was written that nobody said.

Why it exists in a voice agent: a WER of 5% can still lose every word that the
specialist needs.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import NamedTuple

from p11_asr.eval.normalize import basic
from p11_asr.lexicon import code_words, load

LONGEST_CODE_WORDS = 4          # "governing vessel twenty six"


class Found(NamedTuple):
    kind: str                   # "name" or "code"
    key: str
    start: int                  # word positions
    end: int


@lru_cache(maxsize=None)
def _tables(size: int) -> tuple[dict, dict, int]:
    names = {p.key for p in load(size)}
    codes = {tuple(code_words(p.code).split()): p.code for p in load(size)}
    return names, codes, max(map(len, names))


def _code_at(words: list[str], i: int, codes: dict) -> Found | None:
    for n in range(LONGEST_CODE_WORDS, 1, -1):
        hit = codes.get(tuple(words[i:i + n]))
        if hit and i + n <= len(words):
            return Found("code", hit, i, i + n)
    return None


# [S12] the longest name that starts at this word, spaces ignored
def _name_at(words: list[str], i: int, names: set, longest: int) -> Found | None:
    best, joined = None, ""
    for j in range(i, len(words)):
        joined += words[j]
        if len(joined) > longest:
            break
        if joined in names:
            best = Found("name", joined, i, j + 1)
    return best


def find(text: str, size: int = 361) -> list[Found]:
    """Points in the order they appear, longest match first, no overlaps."""
    names, codes, longest = _tables(size)
    words, i, found = basic(text).split(), 0, []
    while i < len(words):
        hit = _code_at(words, i, codes) or _name_at(words, i, names, longest)
        if hit:
            found.append(hit)
        i = hit.end if hit else i + 1
    return found


class Tally(NamedTuple):
    said: int
    right: int
    wrong_point: int
    false_alarm: int


# [S4] count the point names on their own
def compare(said: list[tuple[str, str]], text: str) -> tuple[Tally, list[bool]]:
    """`said` is a list of (kind, key). Returns the counts, and right or wrong per spoken point."""
    written = Counter((f.kind, f.key) for f in find(text))
    marks = []
    for point in said:
        hit = written[tuple(point)] > 0
        written[tuple(point)] -= hit
        marks.append(hit)
    lost, spare = marks.count(False), sum(written.values())
    return Tally(len(said), sum(marks), min(lost, spare), max(0, spare - lost)), marks


def false_alarms(ref: str, hyp: str) -> int:
    """Points in the output beyond those in the reference. For ordinary text such as audiobooks."""
    extra = Counter((f.kind, f.key) for f in find(hyp)) - Counter((f.kind, f.key) for f in find(ref))
    return sum(extra.values())
