"""One resumable training loop for every model in this build.

What it is: batches of similar length, AdamW with a warm-up and a cosine fall,
gradient clipping, a check on dev speakers, and the best checkpoint kept. The
labels are the 29 symbols of the pretrained recognizer, so the same decoders
work on every model. The CTC loss is PyTorch's, which P8 matched from scratch.

Why it exists in a voice agent: runs of several hours on a shared machine have
to survive being stopped.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Callable, NamedTuple

import numpy as np
import torch
from torch import nn

from p11_asr import CACHE_DIR, SEED
from p11_asr.eval import score
from p11_asr.posteriors import letters

RUN_DIR = CACHE_DIR / "models"
WARMUP_SHARE, LOWEST_LR_SHARE = 0.05, 0.02
POOL_BATCHES = 40               # sort by length inside pools of this many batches


class Item(NamedTuple):
    name: str
    speaker: str
    load: Callable[[], np.ndarray]      # frames x width
    seconds: float
    text: str


class Batch(NamedTuple):
    x: torch.Tensor
    frames: torch.Tensor
    targets: torch.Tensor
    lengths: torch.Tensor


@dataclass(frozen=True)
class Plan:
    steps: int
    batch: int = 8
    lr: float = 1e-3
    clip: float = 5.0
    seed: int = SEED
    check_every: int = 500


def encode(text: str) -> list[int]:
    where = {s: i for i, s in enumerate(letters())}
    return [where[c] for c in text.upper() if c in where]


def collate(items: list[Item], change=None) -> Batch:
    xs = [torch.from_numpy(np.asarray(i.load(), dtype=np.float32)) for i in items]
    if change:
        xs = [change(x) for x in xs]
    labels = [torch.tensor(encode(i.text)) for i in items]
    return Batch(nn.utils.rnn.pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
                 torch.cat(labels), torch.tensor([len(y) for y in labels]))


def bucketed(items: list[Item], batch: int, rng: np.random.Generator):
    """Endless batches of similar length, in random order."""
    while True:
        order = rng.permutation(len(items))
        for a in range(0, len(order), batch * POOL_BATCHES):
            pool = sorted(order[a:a + batch * POOL_BATCHES], key=lambda i: items[i].seconds)
            groups = [pool[b:b + batch] for b in range(0, len(pool), batch)]
            for g in rng.permutation(len(groups)):
                yield [items[i] for i in groups[g]]


def learning_rate(step: int, plan: Plan) -> float:
    warmup = max(1, int(WARMUP_SHARE * plan.steps))
    if step < warmup:
        return plan.lr * (step + 1) / warmup
    done = (step - warmup) / max(1, plan.steps - warmup)
    return plan.lr * (LOWEST_LR_SHARE + (1 - LOWEST_LR_SHARE) * 0.5 * (1 + math.cos(math.pi * done)))


def count_weights(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def ctc_loss(model, batch: Batch) -> torch.Tensor:
    log_probs, frames = model(batch.x, batch.frames)
    return nn.functional.ctc_loss(log_probs.transpose(0, 1), batch.targets, frames, batch.lengths, zero_infinity=True)


@torch.no_grad()
def scores_of(model, items: list[Item], batch: int = 8) -> dict[str, np.ndarray]:
    """name -> log probabilities, frames x 29."""
    model.eval()
    out, order = {}, sorted(items, key=lambda i: i.seconds)
    for a in range(0, len(order), batch):
        group = order[a:a + batch]
        b = collate(group)
        log_probs, frames = model(b.x, b.frames)
        out |= {i.name: lp[:n].numpy() for i, lp, n in zip(group, log_probs, frames)}
    model.train()
    return out


def greedy_letters(log_probs: np.ndarray) -> str:
    from p08_saynumber.decoders import greedy
    return " ".join("".join(letters()[s] for s in greedy(log_probs).label).split())


def check(model, items: list[Item]):
    """Greedy WER and CER."""
    found = scores_of(model, items)
    return score([i.text for i in items], [greedy_letters(found[i.name]) for i in items], [i.speaker for i in items])


class Run:
    """A training run that saves itself at every check, so that it can stop and go on."""

    def __init__(self, name: str, plan: Plan, make: Callable[[], nn.Module]) -> None:
        self.name, self.plan, self.dir = name, plan, RUN_DIR / name
        torch.manual_seed(plan.seed)
        self.model = make()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), plan.lr, weight_decay=0.01)
        self.step, self.best, self.log, self.seconds = 0, math.inf, [], 0.0
        if (self.dir / "last.pt").exists():
            self._load()

    def _load(self) -> None:
        saved = torch.load(self.dir / "last.pt", weights_only=True)
        if saved["plan"] != asdict(self.plan):
            raise ValueError(f"run '{self.name}' was started with other settings. Use a new --name.")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        self.step, self.best, self.log, self.seconds = (saved[k] for k in ("step", "best", "log", "seconds"))

    def _save(self, cer: float) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if cer < self.best:
            self.best = cer
            torch.save(self.model.state_dict(), self.dir / "best.pt")
        state = {"plan": asdict(self.plan), "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "rng": torch.get_rng_state(), "step": self.step, "best": self.best, "log": self.log,
                 "seconds": self.seconds}
        torch.save(state, self.dir / "last.part")
        (self.dir / "last.part").rename(self.dir / "last.pt")
        (self.dir / "log.json").write_text(json.dumps(
            {"plan": asdict(self.plan), "weights": count_weights(self.model), "seconds": round(self.seconds),
             "log": self.log}))

    def train_step(self, batch: Batch) -> float:
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate(self.step, self.plan)
        self.optimizer.zero_grad()
        loss = ctc_loss(self.model, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.plan.clip)
        self.optimizer.step()
        self.step += 1
        return loss.item()

    def fit(self, train: list[Item], dev: list[Item], change=None, minutes: float = math.inf) -> None:
        """Train to the plan's last step, or until the minutes are up."""
        batches = bucketed(train, self.plan.batch, np.random.default_rng(self.plan.seed))
        for _ in range(self.step):
            next(batches)
        started, before, recent = time.time(), self.seconds, []
        self.model.train()
        while self.step < self.plan.steps:
            recent.append(self.train_step(collate(next(batches), change)))
            late = time.time() - started > 60 * minutes
            if self.step % self.plan.check_every == 0 or self.step == self.plan.steps or late:
                self.seconds = before + time.time() - started
                s = check(self.model, dev)
                self.log.append({"step": self.step, "loss": float(np.mean(recent)), "cer": s.cer, "wer": s.wer})
                self._save(s.cer)
                print(f"{self.name:<18} step {self.step:>5}  loss {np.mean(recent):6.3f}  dev CER {100 * s.cer:5.1f}%"
                      f"  WER {100 * s.wer:5.1f}%  {self.seconds / 60:6.1f} min", flush=True)
                recent = []
            if late:
                break


def load_best(name: str, make: Callable[[], nn.Module]) -> nn.Module:
    path = RUN_DIR / name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"model '{name}'. Train it first, see the README.")
    model = make()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()
