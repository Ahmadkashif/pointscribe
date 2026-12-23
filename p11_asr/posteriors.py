"""Run a pretrained recognizer once and keep its frame scores.

What it is: wav2vec2-base-960h turns 16 kHz audio into one row of letter scores
every 20 ms. That is the slow part. Decoding can then be repeated a hundred
times on the saved rows, with no network.

The model has 32 symbols. Symbol 0 (<pad>) is the CTC blank and "|" is the
space between words. Three symbols are never spoken, so `letters_only` drops
them for the beam decoders.

This model expects each clip to be scaled to mean 0 and variance 1. Its model
card asks for that. WavLM asks for the opposite, so every model's own setting is
read from its files.

Why it exists in a voice agent: tuning is cheap when the acoustic model runs
once.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from p11_asr import CACHE_DIR
from p11_asr.fetch import model_folder

MODEL = "base-960h"
FRAME_S = 0.02
NEVER_SPOKEN = (1, 2, 3)            # <s>, </s>, <unk>


def scale(audio: np.ndarray) -> np.ndarray:
    return (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)


@lru_cache(maxsize=1)
def vocabulary() -> tuple[str, ...]:
    """The model's 32 symbols in order, with "|" as a space and "" for the blank."""
    ids = json.loads((model_folder(MODEL) / "vocab.json").read_text())
    names = sorted(ids, key=ids.get)
    return tuple({"<pad>": "", "|": " "}.get(n, n) for n in names)


def letters() -> tuple[str, ...]:
    """Blank, space, then the letters and the apostrophe: 29 symbols."""
    return tuple(s for i, s in enumerate(vocabulary()) if i not in NEVER_SPOKEN)


def letters_only(log_probs: np.ndarray) -> np.ndarray:
    kept = np.delete(log_probs, NEVER_SPOKEN, axis=1)
    return kept - np.logaddexp.reduce(kept, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def network():
    from transformers import Wav2Vec2ForCTC
    from transformers.utils import logging
    logging.set_verbosity_error()
    return Wav2Vec2ForCTC.from_pretrained(model_folder(MODEL), local_files_only=True).eval()


# [S6] a score for every letter, every 20 ms
def listen(audio: np.ndarray, scaled: bool = True) -> np.ndarray:
    """Log probabilities, frames x 32."""
    import torch
    x = torch.from_numpy(np.asarray(scale(audio) if scaled else audio, dtype=np.float32))[None]
    with torch.inference_mode():
        return network()(x).logits[0].log_softmax(-1).numpy()


def saved(group: str, name: str) -> Path:
    return CACHE_DIR / "scores" / group / f"{name}.npy"


def scores_for(group: str, name: str, path, waiting=lambda: None) -> np.ndarray:
    """From disk if it's there, otherwise run the network and save."""
    from p11_asr.librispeech import read
    file = saved(group, name)
    if not file.exists():
        waiting()
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part.npy")
        np.save(part, listen(read(path)))
        part.rename(file)
    return np.load(file)
