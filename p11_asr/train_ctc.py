"""A small speech recognizer trained from nothing on 5 hours of audiobooks.

What it is: P2's log-mel picture, two convolutions that shrink time by 4, three
two-way GRU layers, and one score per letter: about 5 million weights, trained
with CTC. SpecAugment hides random bands and stretches of the picture, so the
network can't lean on any one part.

The spec's target (WER under 30%) assumed 100 hours and a GPU. This is the
"without pretraining" row beside the pretrained encoders, on the same 5 hours.

Why it exists in a voice agent: it shows what the pretrained models are worth.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from p08_saynumber.models import flip_real, keep_mask
from p11_asr import CACHE_DIR, SAMPLE_RATE_HZ
from p11_asr import librispeech
from p11_asr.features import TRAIN_SET
from p11_asr.posteriors import letters
from p11_asr.training import Item, Plan

N_MELS, STRIDE = 80, 4
CHANNELS, WIDTH, HIDDEN, LAYERS, DROPOUT = 32, 256, 320, 3, 0.15
FREQ_HIDE, TIME_HIDE_SHARE, PATCHES = 20, 0.05, 2          # SpecAugment

# name -> (training split, plan, SpecAugment). The last two differ in one thing only
RUNS = {
    "scratch": (TRAIN_SET, Plan(steps=2790), True),
    "scratch-plain": (TRAIN_SET, Plan(steps=1200), False),
    "scratch-specaug": (TRAIN_SET, Plan(steps=1200), True),
}


class SmallRecognizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(1, CHANNELS, 3, 2, 1), nn.ReLU(),
                                   nn.Conv2d(CHANNELS, CHANNELS, 3, 2, 1), nn.ReLU())
        self.enter = nn.Sequential(nn.Linear(CHANNELS * N_MELS // STRIDE, WIDTH), nn.LayerNorm(WIDTH))
        sizes = [WIDTH] + [2 * HIDDEN] * (LAYERS - 1)
        self.ahead = nn.ModuleList([nn.GRU(n, HIDDEN, batch_first=True) for n in sizes])
        self.back = nn.ModuleList([nn.GRU(n, HIDDEN, batch_first=True) for n in sizes])
        self.drop = nn.Dropout(DROPOUT)
        self.head = nn.Linear(2 * HIDDEN, len(letters()))

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x is batch x frames x mels. Returns log probabilities and the new lengths."""
        x = self.convs(x[:, None]).transpose(1, 2).flatten(2)
        frames = (frames + STRIDE - 1) // STRIDE
        x = self.enter(x) * keep_mask(frames, x.shape[1])[..., None]
        for ahead, back in zip(self.ahead, self.back):
            x = self.drop(torch.cat([ahead(x)[0], flip_real(back(flip_real(x, frames))[0], frames)], -1))
        return self.head(x).log_softmax(-1), frames


# [S20] hide random bands of pitch and stretches of time
def spec_augment(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    for _ in range(PATCHES):
        width = int(torch.randint(0, FREQ_HIDE + 1, ()))
        low = int(torch.randint(0, x.shape[1] - width + 1, ()))
        x[:, low:low + width] = 0
        length = int(torch.randint(0, max(1, int(TIME_HIDE_SHARE * len(x))) + 1, ()))
        start = int(torch.randint(0, len(x) - length + 1, ()))
        x[start:start + length] = 0
    return x


def mel_picture(path) -> np.ndarray:
    """Frames x 80, each band scaled to mean 0 and variance 1 over the clip."""
    from p02_features.logmel import log_mel
    x = log_mel(librispeech.read(path), SAMPLE_RATE_HZ, n_fft=400, hop=160, n_mels=N_MELS).T
    return (x - x.mean(0)) / (x.std(0) + 1e-3)


def _cached(u: librispeech.Utterance) -> np.ndarray:
    file = CACHE_DIR / "mel" / f"{u.name}.npy"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part.npy")
        np.save(part, mel_picture(u.path).astype(np.float16))
        part.rename(file)
    return np.load(file)


def items(utterances) -> list[Item]:
    return [Item(u.name, u.speaker, lambda u=u: _cached(u), u.seconds, u.text) for u in utterances]
