"""The invented charting sentences, and the rule that keeps the test set secret.

What it is: a sentence is stored with its points marked, "needled [LR3|Tai Chong]".
"[LR3|code]" means the code is spoken, "liver three". "[x|Yin Tang]" is a real
point that was left out of the lexicon on purpose.

The test file was written and frozen before any setting was tuned. Its hash is
below, and a test fails if one letter changes.

Why it exists in a voice agent: test sentences that leak into a language model
give a score that no customer will ever see.
"""
from __future__ import annotations

import hashlib
import re
from typing import NamedTuple

from p11_asr import PACKAGE_DIR
from p11_asr.lexicon import by_code, code_words

TEST_SHA256 = "93a90f7fe14c10bf8c880c7a812f24df0bc0a4c3585ffa9bb08ad898a8ff9a36"
_MARK = re.compile(r"\[([^|\]]+)\|([^\]]+)\]")


class Sentence(NamedTuple):
    number: int
    text: str                           # as spoken, points as words
    said: tuple[tuple[str, str], ...]   # (kind, key) of each listed point
    codes: tuple[str, ...]              # the code of each listed point
    extra: str                          # a real point that is not in the lexicon, or ""
    marked: str


def _spoken(match) -> str:
    code, form = match.groups()
    return code_words(code) if form == "code" else form.lower()


def parse(line: str, number: int = 0) -> Sentence:
    said, codes, extra = [], [], ""
    for code, form in _MARK.findall(line):
        if code == "x":
            extra = form.lower()
            continue
        said.append(("code", code) if form == "code" else ("name", by_code()[code].key))
        codes.append(code)
    return Sentence(number, _MARK.sub(_spoken, line), tuple(said), tuple(codes), extra, line)


def path(name: str):
    return PACKAGE_DIR / f"sentences_{name}.txt"


def load(name: str) -> list[Sentence]:
    """name is "dev" or "test"."""
    return [parse(line, i) for i, line in enumerate(path(name).read_text().splitlines()) if line.strip()]


def test_hash() -> str:
    return hashlib.sha256(path("test").read_bytes()).hexdigest()


# [S9] any run of four words from a test sentence, with the points cut out
def word_runs(line: str, n: int = 4) -> set[tuple[str, ...]]:
    runs = set()
    for piece in _MARK.split(line)[::3]:
        words = re.findall(r"[a-z']+", piece.lower())
        runs |= {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
    return runs
