"""The slow jobs, each safe to stop and start again.

What it is: every job walks through a list and skips what is already saved.
`part` and `parts` split a list between processes.

Why it exists in a voice agent: the acoustic model should run once per clip,
and never twice.
"""
from __future__ import annotations

from p11_asr import librispeech, posteriors, speak

SCORE_SETS = ("dev", "test", "charting-dev", "charting-test", "charting-dev-misread", "charting-test-misread")


def clips(group: str) -> list[tuple[str, object]]:
    """(name, path) of every clip in a set. Charting clips are rendered first if they're missing."""
    if group == "dev":
        return [(u.name, u.path) for u in librispeech.subset("dev-clean")]
    if group == "test":
        return [(u.name, u.path) for u in librispeech.load("test-clean")]
    _, split, *style = group.split("-")
    return [(p.stem, p) for _, _, p in speak.render(split, style[0] if style else "trained")]


def run_scores(group: str, part: int = 0, parts: int = 1) -> int:
    todo = clips(group)[part::parts]
    for name, path in todo:
        posteriors.scores_for(group, name, path)
    return len(todo)


def run_features(encoder: str, group: str, layers: bool, part: int = 0, parts: int = 1) -> int:
    from p11_asr.features import keep_layers, keep_mix, sets
    from p11_asr.heads import learned_weights
    todo = sets(group)[part::parts]
    weights = None if layers else learned_weights(encoder)
    for u in todo:
        if layers:
            keep_layers(encoder, u)
        else:
            keep_mix(encoder, u, weights)
    return len(todo)


def run_mels(part: int = 0, parts: int = 1) -> int:
    from p11_asr.features import TRAIN_SET, sets
    from p11_asr.train_ctc import _cached
    todo = [u for g in (TRAIN_SET, "dev", "test-1h") for u in sets(g)][part::parts]
    for u in todo:
        _cached(u)
    return len(todo)


def run_training(name: str, minutes: float) -> None:
    """name: scratch, scratch-plain, scratch-specaug, probe-<encoder> or head-<encoder>."""
    from p11_asr.features import TRAIN_SET, sets
    from p11_asr.training import Run
    if name.startswith("scratch"):
        from p11_asr.train_ctc import RUNS, SmallRecognizer, items, spec_augment
        split, plan, hide = RUNS[name]
        Run(name, plan, SmallRecognizer).fit(items(sets(split)), items(sets("dev")),
                                             spec_augment if hide else None, minutes)
        return
    from p11_asr import heads
    kind, encoder = name.split("-", 1)
    make, plan, items_of, split = {"probe": (heads.LayerProbe, heads.PROBE_PLAN, heads.probe_items, "train-1h"),
                                   "head": (heads.Head, heads.HEAD_PLAN, heads.head_items, TRAIN_SET)}[kind]
    Run(name, plan, make).fit(items_of(encoder, split), items_of(encoder, "dev"), None, minutes)
