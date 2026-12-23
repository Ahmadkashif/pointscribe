"""Run each pretrained encoder once, and keep what its layers say.

What it is: wav2vec 2.0, HuBERT and WavLM all have the same shape: a stack of
convolutions, then 12 transformer layers, 768 numbers every 20 ms. They learned
from 960 hours of audio without text. Here they are frozen: nothing in them
changes.

Two passes. On 1 hour of training audio, all 13 layer outputs are kept, and
heads.py learns how much to use each layer. Then 5 hours are kept as that one
mix. Keeping all layers for them would take 18 GB per encoder.

Why it exists in a voice agent: this is how a team without GPUs can still use a
large speech model with its own labels.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import json
import numpy as np
import torch

from p11_asr import CACHE_DIR, librispeech
from p11_asr.fetch import model_folder
from p11_asr.posteriors import scale

ENCODERS = ("wav2vec2", "hubert", "wavlm")
N_STATES, WIDTH = 13, 768
FEATURE_DIR = CACHE_DIR / "features"
TRAIN_SET = "train-5h"               # for the heads and the from-scratch model
DEV_S = 1200.0                      # 20 minutes of dev-clean, to pick checkpoints


def sets(name: str) -> list[librispeech.Utterance]:
    """The utterances behind each set of features."""
    if name.startswith("train-"):
        return list(librispeech.load(name))
    return librispeech.subset("dev-clean", DEV_S) if name == "dev" else librispeech.subset("test-clean")


@lru_cache(maxsize=1)
def encoder(name: str):
    from transformers import AutoModel
    from transformers.utils import logging
    logging.set_verbosity_error()
    return AutoModel.from_pretrained(model_folder(name), local_files_only=True).eval()


@lru_cache(maxsize=None)
def wants_scaling(name: str) -> bool:
    return json.loads((model_folder(name) / "preprocessor_config.json").read_text())["do_normalize"]


def layer_states(name: str, audio: np.ndarray) -> torch.Tensor:
    """13 x frames x 768. State 0 goes into the first transformer layer. Each frame is scaled like SUPERB does."""
    x = scale(audio) if wants_scaling(name) else audio
    with torch.inference_mode():
        states = encoder(name)(torch.from_numpy(np.asarray(x, np.float32))[None], output_hidden_states=True)
        return torch.stack([torch.nn.functional.layer_norm(h[0], (WIDTH,)) for h in states.hidden_states])


def mix(states: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.einsum("lfw,l->fw", states, weights)


def _file(name: str, kind: str, utterance: str) -> Path:
    return FEATURE_DIR / name / kind / f"{utterance}.npy"


def _save(file: Path, x: torch.Tensor) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part.npy")
    np.save(part, x.numpy().astype(np.float16))
    part.rename(file)


def keep_layers(name: str, u: librispeech.Utterance) -> np.ndarray:
    file = _file(name, "layers", u.name)
    if not file.exists():
        _save(file, layer_states(name, librispeech.read(u.path)))
    return np.load(file, mmap_mode="r")


def keep_mix(name: str, u: librispeech.Utterance, weights: torch.Tensor) -> np.ndarray:
    file = _file(name, "mix", u.name)
    if not file.exists():
        layers = _file(name, "layers", u.name)
        states = torch.from_numpy(np.load(layers).astype(np.float32)) if layers.exists() else \
            layer_states(name, librispeech.read(u.path))
        _save(file, mix(states, weights))
    return np.load(file)
