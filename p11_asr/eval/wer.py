"""Word and character error rates, with intervals that respect who is speaking.

What it is: WER = (wrong + missing + extra words) / words in the reference.
Extra words count, so WER can pass 100%. The counting is done by `jiwer`. P5
builds the edit-distance table from scratch.

The interval redraws groups (speakers, or sentences), then recomputes the
rate. Utterances by one speaker are alike, so redrawing single utterances would
make the interval too narrow.

Why it exists in a voice agent: a 0.2 point gain means nothing without knowing
how much the score moves when the speakers change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import jiwer
import numpy as np

REDRAWS = 1000


@dataclass
class Score:
    wer: float
    cer: float
    low: float
    high: float
    words: int
    wrong: int
    missing: int
    extra: int
    utterances: int

    def as_dict(self) -> dict:
        return asdict(self)


def interval(top, bottom, groups, redraws: int = REDRAWS, seed: int = 0) -> tuple[float, float]:
    """95% range of sum(top) / sum(bottom) when whole groups are redrawn."""
    names, where = np.unique(np.asarray(groups), return_inverse=True)
    tops = np.bincount(where, weights=np.asarray(top, float), minlength=len(names))
    bottoms = np.bincount(where, weights=np.asarray(bottom, float), minlength=len(names))
    picks = np.random.default_rng(seed).integers(0, len(names), (redraws, len(names)))
    total = bottoms[picks].sum(1)
    rates = tops[picks].sum(1)[total > 0] / total[total > 0]
    return (float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))) if len(rates) else (0.0, 1.0)


def _edits(chunk_list) -> tuple[int, int, int]:
    counts = {"substitute": 0, "delete": 0, "insert": 0}
    for c in chunk_list:
        if c.type in counts:
            counts[c.type] += max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx)
    return counts["substitute"], counts["delete"], counts["insert"]


def _not_empty(refs, hyps) -> None:
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} outputs")
    if not refs or any(not r.strip() for r in refs):
        raise ValueError("every reference needs at least one word after normalizing")


def per_utterance(refs: list[str], hyps: list[str]) -> list[tuple[int, int, int]]:
    """(wrong, missing, extra) words for each pair."""
    _not_empty(refs, hyps)
    return [_edits(chunks) for chunks in jiwer.process_words(refs, hyps).alignments]


# [S4] errors over reference words. Extra words count, so this can pass 100%
def score(refs, hyps, groups=None, normalize=None, seed: int = 0) -> Score:
    clean = normalize or (lambda t: t)
    refs, hyps = [clean(r) for r in refs], [clean(h) for h in hyps]
    edits = np.array(per_utterance(refs, hyps))
    lengths = np.array([len(r.split()) for r in refs])
    errors = edits.sum(1)
    low, high = interval(errors, lengths, range(len(refs)) if groups is None else groups, seed=seed)
    wrong, missing, extra = (int(v) for v in edits.sum(0))
    return Score(float(errors.sum() / lengths.sum()), float(jiwer.cer(refs, hyps)), low, high,
                 int(lengths.sum()), wrong, missing, extra, len(refs))


def paired_change(refs, before, after, groups, normalize=None, redraws: int = REDRAWS, seed: int = 0) -> dict:
    """WER(after) - WER(before) on the same utterances, with a 95% range."""
    clean = normalize or (lambda t: t)
    refs = [clean(r) for r in refs]
    a, b = (np.array(per_utterance(refs, [clean(h) for h in hyps])).sum(1) for hyps in (before, after))
    lengths = [len(r.split()) for r in refs]
    low, high = interval(b - a, lengths, groups, redraws, seed)
    return {"change": float((b - a).sum() / sum(lengths)), "low": low, "high": high,
            "relative": float((b - a).sum() / max(a.sum(), 1))}


def align(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """One (kind, reference word, output word) per step. Kinds: ok, wrong, missing, extra."""
    r, h, steps = ref.split(), hyp.split(), []
    names = {"equal": "ok", "substitute": "wrong", "delete": "missing", "insert": "extra"}
    for c in jiwer.process_words(ref, hyp).alignments[0]:
        left, right = r[c.ref_start_idx:c.ref_end_idx], h[c.hyp_start_idx:c.hyp_end_idx]
        for k in range(max(len(left), len(right))):
            steps.append((names[c.type], left[k] if k < len(left) else "", right[k] if k < len(right) else ""))
    return steps
