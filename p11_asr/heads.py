"""Train the same small CTC head on three frozen encoders, and compare them.

What it is: the head is one two-way LSTM layer and one score per letter. The
encoder never changes, so its output is computed once, by features.py. That is
the only way to compare three large encoders on 5 hours of labels without a GPU.

This is a frozen encoder with a trained head. It is not a fine-tune, and its
numbers can't be set against fine-tuned ones as equals.

Step 1, `probe`: on 1 hour, learn the head and one weight per layer. The
weights show which layers carry the letter sounds. This is the SUPERB method.
Step 2, `head`: keep those weights, and train on the mix over 5 hours.

Why it exists in a voice agent: "which speech model should we build on?" is a
real question, and this answers it on your own labels.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn

from p08_saynumber.models import flip_real
from p11_asr.features import ENCODERS, N_STATES, WIDTH, keep_layers, keep_mix, sets
from p11_asr.posteriors import letters
from p11_asr.training import RUN_DIR, Item, Plan, load_best

HIDDEN, DROPOUT = 320, 0.1
PROBE_PLAN = Plan(steps=600, check_every=200)
HEAD_PLAN = Plan(steps=1860, check_every=310)        # 10 passes over the 5 hours


class Head(nn.Module):
    """Two plain LSTMs, one fed backwards. PyTorch's packed version took 23 times longer per step on one CPU thread."""

    def __init__(self) -> None:
        super().__init__()
        self.drop = nn.Dropout(DROPOUT)
        self.ahead = nn.LSTM(WIDTH, HIDDEN, batch_first=True)
        self.back = nn.LSTM(WIDTH, HIDDEN, batch_first=True)
        self.out = nn.Linear(2 * HIDDEN, len(letters()))

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(x)
        x = torch.cat([self.ahead(x)[0], flip_real(self.back(flip_real(x, frames))[0], frames)], -1)
        return self.out(self.drop(x)).log_softmax(-1), frames


# [S22] one learned weight per layer, then the head
class LayerProbe(nn.Module):
    """x is batch x frames x (13 * 768)."""

    def __init__(self) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(N_STATES))
        self.head = Head()

    def layer_weights(self) -> torch.Tensor:
        return self.weights.softmax(0)

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        layers = x.unflatten(-1, (N_STATES, WIDTH))
        return self.head(torch.einsum("bflw,l->bfw", layers, self.layer_weights()), frames)


def _all_layers(name: str, u) -> np.ndarray:
    x = np.asarray(keep_layers(name, u))
    return x.transpose(1, 0, 2).reshape(x.shape[1], -1)


def probe_items(name: str, group: str) -> list[Item]:
    return [Item(u.name, u.speaker, lambda u=u: _all_layers(name, u), u.seconds, u.text) for u in sets(group)]


def learned_weights(name: str) -> torch.Tensor:
    """The layer mix that the probe learned, frozen from here on."""
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name!r}, choose from {ENCODERS}")
    return load_best(f"probe-{name}", LayerProbe).layer_weights().detach()


def head_items(name: str, group: str) -> list[Item]:
    weights = learned_weights(name)
    return [Item(u.name, u.speaker, lambda u=u: keep_mix(name, u, weights), u.seconds, u.text) for u in sets(group)]


def log_of(run: str) -> dict:
    return json.loads((RUN_DIR / run / "log.json").read_text())
