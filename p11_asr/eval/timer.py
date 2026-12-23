"""Real-time factor: compute time divided by audio time.

What it is: 0.1 means that one minute of audio takes six seconds of work. The
timer keeps every run, so that it can report the median and a slow case.

Why it exists in a voice agent: an accurate recognizer that can't keep up with
the speaker is no use in a live call.
"""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np


class Timer:
    """with timer("decode"): ...   then timer.summary(audio_seconds)"""

    def __init__(self) -> None:
        self.runs: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def __call__(self, stage: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.runs[stage].append(time.perf_counter() - start)

    def summary(self, audio_s: float) -> dict:
        """`audio_s` is the total audio that every stage worked through."""
        return {stage: {"rtf": sum(t) / audio_s, "median_ms": 1000 * float(np.median(t)),
                        "p95_ms": 1000 * float(np.percentile(t, 95)), "runs": len(t)}
                for stage, t in self.runs.items()}
