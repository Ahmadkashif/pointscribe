"""Teach a big language model new names by editing its file. No LM toolkit needed.

What it is: an ARPA file is text. Each line has a log10 probability, one to
three words, and a back-off weight: what to multiply by when the longer phrase
was never seen. The `kenlm` package can read these files but can't build them.

The new model is a mixture: with chance `share`, the next words are a point
name, all names equally likely, otherwise the old model speaks. For a context h
that also occurs in names, the weight of the name list is

    weight(h) = share * L(h) / ((1 - share) * P(h) + share * L(h))

L(h) is how much of the name list is h. So after TAI, a rare word, the next word
is very likely CHONG. After HE, a common word, almost nothing changes. Old
entries after h shrink by (1 - weight), and so does the back-off weight, so the
probabilities still add up to about 1.

Only names go in. No sentence is used.

Why it exists in a voice agent: a word the language model has never seen is
nearly impossible to write. QI, GUAN and XIN are missing from the big model.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from p11_asr import BIG_LM, CACHE_DIR
from p11_asr.lexicon import names

NEVER = -99.0


class NameCounts(NamedTuple):
    one: Counter                # (a,): how often
    two: Counter                # (a, b)
    three: Counter              # (a, b, c)
    words: int


def count_names(size: int = 361) -> NameCounts:
    """Word, pair and triple counts over the name list, in capitals like the big model."""
    split = [tuple(n.upper().split()) for n in names(size)]
    grams = [Counter(w[i:i + n] for w in split for i in range(len(w) - n + 1)) for n in (1, 2, 3)]
    return NameCounts(*grams, sum(len(w) for w in split))


def _next_words(longer: Counter) -> dict[tuple, dict[str, float]]:
    """context -> {next word: share}"""
    out: dict[tuple, Counter] = {}
    for gram, n in longer.items():
        out.setdefault(gram[:-1], Counter())[gram[-1]] += n
    return {h: {w: n / sum(c.values()) for w, n in c.items()} for h, c in out.items()}


def read_arpa(path: Path):
    """Yield (order, log10 probability, words, log10 back-off)."""
    order = 0
    with open(path) as f:
        for line in f:
            if line.startswith("\\"):
                order = int(line[1]) if line[1].isdigit() else 0
            elif order and line.strip():
                p, words, *back = line.rstrip("\n").split("\t")
                yield order, float(p), tuple(words.split(" ")), float(back[0]) if back else 0.0


class Needed(NamedTuple):
    """The few old entries that the new numbers depend on."""
    one: dict
    two: dict


def _look_up(path: Path, counts: NameCounts) -> Needed:
    one, two = {}, {}
    for order, p, words, back in read_arpa(path):
        if order == 1 and words in counts.one:
            one[words] = (p, back)
        elif order == 2 and words in counts.two:
            two[words] = (p, back)
        elif order == 3:
            break
    return Needed(one, two)


def _log(x: float) -> float:
    return math.log10(x) if x > 0 else NEVER


# [S11] how strongly the name list speaks after this context
def _weight(share: float, in_names: float, in_old: float) -> float:
    return share * in_names / ((1 - share) * in_old + share * in_names)


def _old_two(needed: Needed, a: str, b: str) -> float:
    """P(b | a) in the old model, backing off if the pair was never seen."""
    if (a, b) in needed.two:
        return 10 ** needed.two[a, b][0]
    p_b = 10 ** needed.one.get((b,), (NEVER, 0))[0]
    return 10 ** needed.one.get((a,), (0, 0.0))[1] * p_b


def _mix(share: float, counts: NameCounts, needed: Needed):
    """New probabilities for words and pairs that occur in names, and each context's weight."""
    n = counts.words
    one = {w: (1 - share) * 10 ** needed.one.get(w, (NEVER, 0))[0] + share * c / n for w, c in counts.one.items()}
    after_one, after_two = _next_words(counts.two), _next_words(counts.three)
    weight_one = {h: _weight(share, counts.one[h] / n, 10 ** needed.one.get(h, (NEVER, 0))[0]) for h in after_one}
    two = {}
    for h, following in after_one.items():
        for w, part in following.items():
            two[h + (w,)] = (1 - weight_one[h]) * _old_two(needed, *h, w) + weight_one[h] * part
    weight_two = {h: _weight(share, counts.two[h] / n,
                             10 ** needed.one.get(h[:1], (NEVER, 0))[0] * _old_two(needed, *h)) for h in after_two}
    return one, two, weight_one, weight_two, after_two


def _line(p: float, words: tuple, back: float | None) -> str:
    return f"{p:.6g}\t{' '.join(words)}" + ("" if back is None else f"\t{back:.6g}") + "\n"


def _sections(source: Path, share: float, size: int):
    """The three sections of the new file, as lists of lines."""
    counts = count_names(size)
    needed = _look_up(source, counts)
    one, two, weight_one, weight_two, after_two = _mix(share, counts, needed)
    old_share, out = _log(1 - share), ([], [], [])
    left = (set(one), set(two), set(counts.three))
    for order, p, words, back in read_arpa(source):
        if order == 1:
            back += _log(1 - weight_one.get(words, 0.0))
            out[0].append(_line(_log(one[words]) if words in one else p + old_share, words, back))
        elif order == 2:
            kept = p + _log(1 - weight_one.get(words[:1], 0.0))
            back += _log(1 - weight_two.get(words, 0.0))
            out[1].append(_line(_log(two[words]) if words in two else kept, words, back))
        else:
            h = words[:2]
            q = (1 - weight_two.get(h, 0.0)) * 10 ** p + weight_two.get(h, 0.0) * after_two.get(h, {}).get(words[2], 0)
            out[2].append(_line(_log(q), words, None))
        left[order - 1].discard(words)
    out[0].extend(_line(_log(one[w]), w, _log(1 - weight_one.get(w, 0.0))) for w in sorted(left[0]))
    out[1].extend(_line(_log(two[w]), w, _log(1 - weight_two.get(w, 0.0))) for w in sorted(left[1]))
    for words in sorted(left[2]):
        h, back = words[:2], 10 ** needed.two.get(words[:2], (0, 0.0))[1]
        old = back * _old_two(needed, *words[1:])
        # the pair (b, c) is itself in the name list, so this backs off to the old pair
        out[2].append(_line(_log((1 - weight_two[h]) * old + weight_two[h] * after_two[h][words[2]]), words, None))
    return out


def lm_path(share: float, size: int = 361) -> Path:
    return CACHE_DIR / "lm" / f"points_{size}_{share:g}.arpa"


# [S11] an ARPA file is a header with three counts, then three lists
def build(share: float, size: int = 361, source: Path = BIG_LM) -> Path:
    """Write the new model once. About 98 MB."""
    path = lm_path(share, size)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    sections, part = _sections(source, share, size), path.with_suffix(".part")
    with open(part, "w") as f:
        f.write("\\data\\\n" + "".join(f"ngram {i}={len(s)}\n" for i, s in enumerate(sections, 1)))
        for i, lines in enumerate(sections, 1):
            f.write(f"\n\\{i}-grams:\n")
            f.writelines(lines)
        f.write("\n\\end\\\n")
    part.rename(path)
    return path


def vocabulary(path: Path = BIG_LM) -> dict[str, float]:
    """word -> log10 probability, for the single words of a model."""
    out = {}
    for order, p, words, _ in read_arpa(path):
        if order > 1:
            break
        out[words[0]] = p
    return out
