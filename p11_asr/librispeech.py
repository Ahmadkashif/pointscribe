"""Read LibriSpeech with soundfile, and pick fixed subsets.

What it is: a folder per speaker and chapter, flac audio, one transcript file
per chapter. The 10-hour training set from Libri-light has the same layout.

The 1-hour test subset takes the same share from each of the 40 test speakers,
with a fixed seed. Scores on it are always labelled "1-hour subset of
test-clean".

Why it exists in a voice agent: audiobooks aren't phone calls, but everyone
scores on this set, so a number here can be compared.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

from p11_asr import LIBRISPEECH_DIR, SAMPLE_RATE_HZ, SEED, TRAIN_DIR

SUBSET_S = 3600.0
FIVE_HOURS_S = 5 * 3600.0


class Utterance(NamedTuple):
    name: str
    speaker: str
    path: Path
    text: str
    seconds: float


def _read_folder(folder: Path) -> list[Utterance]:
    if not folder.exists():
        raise FileNotFoundError(f"{folder.name}. See the README for the data this build needs.")
    found = []
    for transcript in sorted(folder.rglob("*.trans.txt")):
        for line in transcript.read_text().splitlines():
            name, text = line.split(" ", 1)
            path = transcript.parent / f"{name}.flac"
            if path.exists():
                found.append(Utterance(name, name.split("-")[0], path, text, sf.info(path).duration))
    return found


@lru_cache(maxsize=None)
def load(split: str) -> tuple[Utterance, ...]:
    """split: dev-clean, test-clean, train-10h, train-5h or train-1h. Each training set holds the smaller ones."""
    if split == "train-5h":
        rest = [u for u in load("train-10h") if u not in set(load("train-1h"))]
        return tuple(sorted([*load("train-1h"), *share_out(rest, FIVE_HOURS_S - SUBSET_S)], key=lambda u: u.name))
    folders = {"train-10h": [TRAIN_DIR / "1h", TRAIN_DIR / "9h"], "train-1h": [TRAIN_DIR / "1h"]}
    parts = [u for f in folders.get(split, [LIBRISPEECH_DIR / split]) for u in _read_folder(f)]
    return tuple(sorted(parts, key=lambda u: u.name))


def subset(split: str, seconds: float = SUBSET_S, seed: int = SEED) -> list[Utterance]:
    """About `seconds` of audio, shared equally between the speakers. Always the same pick."""
    return share_out(load(split), seconds, seed)


def share_out(utterances, seconds: float, seed: int = SEED) -> list[Utterance]:
    by_speaker = defaultdict(list)
    for u in utterances:
        by_speaker[u.speaker].append(u)
    rng, chosen = np.random.default_rng(seed), []
    share = seconds / len(by_speaker)
    for speaker in sorted(by_speaker):
        total = 0.0
        for k in rng.permutation(len(by_speaker[speaker])):
            u = by_speaker[speaker][k]
            if total + u.seconds <= share * 1.05:
                chosen.append(u)
                total += u.seconds
    return sorted(chosen, key=lambda u: u.name)


def read(path) -> np.ndarray:
    """Mono float32 audio at 16 kHz."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(1)
    if rate != SAMPLE_RATE_HZ:
        from p01_phoneline.resample import resample_to
        audio = resample_to(audio.astype(float), rate, SAMPLE_RATE_HZ).astype(np.float32)
    return audio


def describe(split: str) -> dict:
    u = load(split)
    return {"split": split, "utterances": len(u), "speakers": len({x.speaker for x in u}),
            "hours": sum(x.seconds for x in u) / 3600}
