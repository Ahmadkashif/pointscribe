"""Fine-tune a whole pretrained encoder with CTC. Meant for a GPU.

What it is: the full version of what heads.py approximates. The convolutions
stay frozen, all 12 transformer layers learn, and a new letter layer sits on
top. On this CPU only `--smoke` is run: a few steps on two short clips, to show
that the loss falls. No score from this script appears in the results.

Published for this recipe, not reproduced here: wav2vec 2.0 BASE on the same 10
hours, 11.1% WER on test-clean with no language model.

Why it exists in a voice agent: with a GPU, this is the next thing to run.
"""
from __future__ import annotations

import numpy as np
import torch

from p11_asr import SEED, librispeech
from p11_asr.features import ENCODERS, wants_scaling
from p11_asr.fetch import model_folder
from p11_asr.posteriors import letters, scale
from p11_asr.training import Plan, encode, learning_rate

FULL_PLAN = Plan(steps=20_000, batch=8, lr=5e-5, clip=1.0)
SMOKE_PLAN = Plan(steps=6, batch=2, lr=1e-4, clip=1.0)


def build(name: str, device: str):
    from transformers import AutoModelForCTC
    from transformers.utils import logging
    logging.set_verbosity_error()
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name!r}, choose from {ENCODERS}")
    torch.manual_seed(SEED)
    model = AutoModelForCTC.from_pretrained(model_folder(name), local_files_only=True, vocab_size=len(letters()),
                                            pad_token_id=0, ctc_loss_reduction="mean", ctc_zero_infinity=True)
    model.freeze_feature_encoder()
    return model.to(device).train()


def batch_of(name: str, utterances, device: str) -> dict:
    """These BASE models were trained without a padding mask, so padding is plain zeros."""
    audio = [librispeech.read(u.path) for u in utterances]
    audio = [torch.from_numpy(np.asarray(scale(x) if wants_scaling(name) else x, np.float32)) for x in audio]
    labels = [torch.tensor(encode(u.text)) for u in utterances]
    pad = torch.nn.utils.rnn.pad_sequence
    return {"input_values": pad(audio, batch_first=True).to(device),
            "labels": pad(labels, batch_first=True, padding_value=-100).to(device)}


def finetune(name: str, smoke: bool, steps: int | None = None) -> list[float]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not smoke:
        raise SystemExit("The full run needs a GPU. Add --smoke for a few steps on two clips.")
    plan = SMOKE_PLAN if smoke else FULL_PLAN
    total = steps or plan.steps
    clips = sorted(librispeech.load("train-1h" if smoke else "train-10h"), key=lambda u: u.seconds)
    clips = clips[:plan.batch] if smoke else clips
    model, rng = build(name, device), np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], plan.lr, weight_decay=0.01)
    losses = []
    for step in range(total):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, plan)
        chosen = clips if smoke else [clips[i] for i in rng.choice(len(clips), plan.batch, replace=False)]
        loss = model(**batch_of(name, chosen, device)).loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), plan.clip)
        optimizer.step()
        losses.append(loss.item())
        print(f"step {step + 1:>5}  loss {losses[-1]:.3f}", flush=True)
    return losses
