"""How long each stage takes, as a share of the audio's length.

What it is: the same clips through the network and through each decoder, one
stage at a time, after a warm-up. It only means something on a quiet computer.

Why it exists in a voice agent: a decoder with a bigger word list costs time on
every sentence.
"""
from __future__ import annotations

from p11_asr import study
from p11_asr.decoders import MODES, Settings, decode
from p11_asr.eval import Timer
from p11_asr.librispeech import read
from p11_asr.posteriors import listen

N_CLIPS = 12


def measure(settings: Settings, repeats: int = 3, count: int = N_CLIPS) -> dict:
    clips = study._speech("dev", count)
    audio = [read(u.path) for u in clips]
    scores = [listen(x) for x in audio]                 # this is the warm-up too
    for mode in MODES:
        decode(scores[0], mode, settings)
    timer = Timer()
    for _ in range(repeats):
        for x, lp in zip(audio, scores):
            with timer("network"):
                listen(x)
            for mode in MODES:
                with timer(mode):
                    decode(lp, mode, settings)
    seconds = repeats * sum(u.seconds for u in clips)
    return {"audio_s": seconds / repeats, "repeats": repeats, "stages": timer.summary(seconds)}
