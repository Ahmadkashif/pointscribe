"""Every way this build turns frame scores into text.

What it is: greedy and beam search come from P8. pyctcdecode adds the KenLM
model and its own hotwords. fusion.py adds our phrase boost. One name per mode,
so that the demo, the tuning and the scores all mean the same thing:

    greedy      best letter per frame
    beam        beam search, no language model
    lm          beam + the big language model
    hotwords    lm + pyctcdecode hotwords, every syllable boosted on its own
    safe        the same, without syllables that are common English words
    our-lm      the same model on our own beam (P8's), no boost
    phrase      our-lm + our boost for whole names
    lexicon-lm  the big model with the names written in
    both        lexicon-lm + phrase boost
    sounds      phrase boost for sounds-like spellings, then the proper name

Why it exists in a voice agent: the acoustic model stays the same for every
customer. The word list is what changes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import kenlm
import numpy as np

from p08_saynumber.decoders import greedy as p8_greedy
from p11_asr import BIG_LM
from p11_asr.fusion import PhraseBoost, WordModel, beginnings, fused_beam
from p11_asr.lexicon import names, syllables
from p11_asr.lexicon_lm import build, vocabulary as lm_words
from p11_asr.sounds import heard_as, write_names
from p11_asr.posteriors import letters, letters_only, vocabulary

MODES = ("greedy", "beam", "lm", "hotwords", "safe", "our-lm", "phrase", "lexicon-lm", "both", "sounds")
COMMON_RANK = 20_000            # a syllable among the most common English words is not a safe hotword
PRUNE = -7.0                    # skip letters below this log probability in a frame
logging.getLogger("pyctcdecode").setLevel(logging.ERROR)


@dataclass(frozen=True)
class Settings:
    alpha: float = 0.5
    beta: float = 1.5
    hotword_weight: float = 10.0        # pyctcdecode's default
    safe_weight: float = 10.0
    phrase_weight: float = 8.0
    both_weight: float = 8.0
    sounds_weight: float = 8.0
    share: float = 1e-3                 # how much of the text is point names, for the lexicon LM
    beam: int = 32
    size: int = 361

    def but(self, **changes) -> "Settings":
        return replace(self, **changes)


# [S7] P8's greedy decoder on a real model's 32 symbols
def greedy_text(log_probs: np.ndarray) -> str:
    symbols = vocabulary()
    return " ".join("".join(symbols[s] for s in p8_greedy(log_probs).label).split())


@lru_cache(maxsize=2)
def _kenlm(path: Path) -> kenlm.Model:
    return kenlm.Model(str(path))


@lru_cache(maxsize=2)
def _known(path: Path) -> set[str]:
    return beginnings(lm_words(path))


@lru_cache(maxsize=None)            # the library never frees a decoder, so build each one once
def _pyctc(path: Path | None):
    from pyctcdecode import build_ctcdecoder
    if path is None:
        return build_ctcdecoder(list(letters()))
    return build_ctcdecoder(list(letters()), str(path), list(lm_words(path)))


@lru_cache(maxsize=None)
def safe_syllables(size: int = 361, rank: int = COMMON_RANK) -> tuple[str, ...]:
    words = lm_words(BIG_LM)
    common = set(sorted(words, key=words.get, reverse=True)[:rank])
    return tuple(s for s in syllables(size) if s.upper() not in common)


def _with_pyctc(log_probs, path, s: Settings, hotwords=None, weight: float = 0.0) -> str:
    decoder = _pyctc(path)
    if path is not None:
        decoder.reset_params(alpha=s.alpha, beta=s.beta)
    return decoder.decode(log_probs, beam_width=s.beam, token_min_logp=PRUNE, hotwords=hotwords,
                          hotword_weight=weight)


def _with_ours(log_probs, path, s: Settings, weight: float) -> str:
    scorers = [WordModel(_kenlm(path), _known(path), letters(), s.alpha, s.beta)]
    if weight:
        scorers.append(PhraseBoost(names(s.size), letters(), weight))
    best = fused_beam(log_probs, scorers, s.beam, PRUNE)[0]
    return " ".join("".join(letters()[i] for i in best.label).split())


@lru_cache(maxsize=None)
def _sounds_like(size: int) -> tuple[dict, frozenset, set]:
    """The spelling table, its words, and every beginning that the beam may explore."""
    table = heard_as(size)
    words = frozenset(w for phrase in table for w in phrase.split())
    return table, words, _known(BIG_LM) | beginnings(words)


@lru_cache(maxsize=4)
def _spelled(size: int) -> dict:
    """Shared beginnings, so that the table is walked once and not once per clip."""
    return PhraseBoost(_sounds_like(size)[0], letters(), 1.0).beginnings


def _with_sounds(log_probs, s: Settings) -> str:
    table, words, known = _sounds_like(s.size)
    scorers = [WordModel(_kenlm(BIG_LM), known, letters(), s.alpha, s.beta, welcome=words),
               PhraseBoost(table, letters(), s.sounds_weight, _spelled(s.size))]
    best = fused_beam(log_probs, scorers, s.beam, PRUNE)[0]
    return write_names(" ".join("".join(letters()[i] for i in best.label).split()), table)


def decode(log_probs: np.ndarray, mode: str, s: Settings = Settings()) -> str:
    """log_probs is frames x 32, straight from posteriors.py. Returns capitals and spaces."""
    if mode == "greedy":
        return greedy_text(log_probs)
    x = letters_only(log_probs)
    if mode == "beam":
        return _with_pyctc(x, None, s)
    if mode == "lm":
        return _with_pyctc(x, BIG_LM, s)
    if mode == "hotwords":
        return _with_pyctc(x, BIG_LM, s, [n.upper() for n in names(s.size)], s.hotword_weight)
    if mode == "safe":
        return _with_pyctc(x, BIG_LM, s, [w.upper() for w in safe_syllables(s.size)], s.safe_weight)
    if mode == "our-lm":
        return _with_ours(x, BIG_LM, s, 0.0)
    if mode == "phrase":
        return _with_ours(x, BIG_LM, s, s.phrase_weight)
    if mode == "lexicon-lm":
        return _with_pyctc(x, build(s.share, s.size), s)
    if mode == "both":
        return _with_ours(x, build(s.share, s.size), s, s.both_weight)
    if mode == "sounds":
        return _with_sounds(x, s)
    raise ValueError(f"unknown mode {mode!r}, choose from {MODES}")
