"""Make two transcripts comparable before counting errors.

What it is: "It's 3 o'clock." and "IT IS THREE O'CLOCK" say the same thing. A
word error rate that counts case and commas measures formatting, not hearing.
Both the reference and the output go through the same rules.

Two levels: `basic` removes case and punctuation. "whisper" also expands
contractions, writes numbers as digits and maps British to American spelling,
using the normalizer published with OpenAI Whisper.

Why it exists in a voice agent: two WER numbers can only be compared if they
used the same normalizer, so every score is saved with its name.
"""
from __future__ import annotations

import re
import unicodedata

_KEEP = re.compile(r"[^a-z0-9' ]+")


# [S5] the plain rules: case, accents, punctuation, spaces
def basic(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.replace("’", "'").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(_KEEP.sub(" ", text).split())


class Normalizer:
    """Normalizer("whisper")("Mr. O'Neil's 2 dogs") -> comparable text."""

    LEVELS = ("none", "basic", "whisper")

    def __init__(self, level: str = "whisper") -> None:
        if level not in self.LEVELS:
            raise ValueError(f"unknown normalizer {level!r}, choose from {self.LEVELS}")
        self.level = level
        self._run = {"none": str, "basic": basic}.get(level) or self._whisper()

    @staticmethod
    def _whisper():
        from whisper.normalizers import EnglishTextNormalizer
        return EnglishTextNormalizer()

    def __call__(self, text: str) -> str:
        return self._run(text)
