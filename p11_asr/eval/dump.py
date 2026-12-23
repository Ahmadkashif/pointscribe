"""Write out what went wrong, one utterance at a time.

Why it exists in a voice agent: an average hides the pattern. Reading twenty
bad lines often shows more than another decimal place.
"""
from __future__ import annotations

import csv
from pathlib import Path

from p11_asr.eval.wer import align, per_utterance


def show(ref: str, hyp: str) -> str:
    """Correct words plain, mistakes as [said>written]. A dash means nothing."""
    return " ".join(r if kind == "ok" else f"[{r or '-'}>{h or '-'}]" for kind, r, h in align(ref, hyp))


def worst(names, refs, hyps, top: int = 20) -> list[dict]:
    """The utterances with the most errors, worst first."""
    rows = [{"name": n, "errors": sum(e), "words": len(r.split()), "text": show(r, h)}
            for n, r, h, e in zip(names, refs, hyps, per_utterance(refs, hyps)) if sum(e)]
    return sorted(rows, key=lambda row: (-row["errors"], row["name"]))[:top]


def dump_errors(path: Path, names, refs, hyps) -> int:
    """Every utterance with an error, as CSV. Returns how many there were."""
    rows = worst(names, refs, hyps, top=len(refs))
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=("name", "errors", "words", "text"), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return len(rows)
