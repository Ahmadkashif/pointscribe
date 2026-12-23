"""Score a real person reading the test sentences.

What it is: a folder of WAV files named by line number. Each one is recognized
in memory and scored with the frozen settings. No audio, frame scores or text
is saved, only the totals.

Why it exists in a voice agent: synthetic voices say every name the same careful
way. A person doesn't.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p11_asr import SAMPLE_RATE_HZ, sentences
from p11_asr.posteriors import listen

SPOKEN_ONCE = "owner"


def read_any(path: Path) -> np.ndarray:
    """Mono at 16 kHz, whatever the file holds."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    g = gcd(rate, SAMPLE_RATE_HZ)
    return resample_poly(audio.mean(1), SAMPLE_RATE_HZ // g, rate // g).astype(np.float32)


def script() -> list[str]:
    return [f"{s.number:03d}  {s.text}" for s in sentences.load("test")]


def recordings(folder: Path) -> list[tuple]:
    """(sentence, frame scores) for each line that was recorded."""
    found = [(s, folder / f"{s.number:03d}.wav") for s in sentences.load("test")]
    found = [(s, p) for s, p in found if p.exists()]
    if not found:
        raise FileNotFoundError(f"no files like 000.wav in {folder}. See recording_script.md.")
    return [(s, listen(read_any(p))) for s, p in found]
