"""P11 Real ASR (Pointscribe): voice charting that gets acupuncture point names right.

What it is: CTC decoding on real speech, language-model fusion, hotword
boosting, and a comparison of pretrained speech encoders. The customer number
is point-name recall: how many spoken points end up in the chart correctly.

Why it exists in a voice agent: general word error rate hides the few words a
specialist cares about. This build measures those words on their own, and
measures what boosting them costs everywhere else.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = DATA_DIR / "p11_models"
CACHE_DIR = DATA_DIR / "p11_cache"
LIBRISPEECH_DIR = DATA_DIR / "LibriSpeech"
TRAIN_DIR = DATA_DIR / "p11_librispeech" / "librispeech_finetuning"
BIG_LM = DATA_DIR / "librispeech_lm" / "3-gram.pruned.1e-7.arpa"
SMALL_LM = DATA_DIR / "librispeech_lm" / "3-gram.pruned.3e-7.arpa"

SAMPLE_RATE_HZ = 16_000
SEED = 11
OWNER = "voice-stack-worker-2"


def cap_threads(n: int) -> None:
    """Cap NumPy and PyTorch at n threads. Environment variables alone are not enough."""
    import torch
    from threadpoolctl import threadpool_limits
    cap_threads.keep = threadpool_limits(n)     # kept alive, or the cap would be lifted
    torch.set_num_threads(n)


def window_held_by_other(owner: str = OWNER) -> bool:
    """True while another worker holds the shared machine's quiet window."""
    lock = PROJECT_DIR.parent / ".quiet-window"
    if not lock.exists():
        return False
    note = lock / "owner.txt"
    return owner not in (note.read_text() if note.exists() else "")


assert os.sep == "/", "paths in this build assume Linux"
