"""A word language model and a phrase boost for P8's prefix beam search.

What it is: P8's beam search calls `scorer(prefix, symbol)` each time a letter is
added. This file supplies two scorers and adds them up.

- WordModel: when a word ends, add alpha * log P(word | the two before it) + beta.
  Alpha is how much to trust the text. Beta pays for each word, because a
  language model alone prefers fewer words.
- PhraseBoost: pays `weight` when a whole name has been spelled. While the name is
  being spelled, it lends a part of that, letter by letter, so that the beam
  doesn't drop it early. If the name isn't finished, the loan is taken back.
  "HE SAID" gets nothing for its HE.

Why it exists in a voice agent: the ready-made hotword list pays for HE and GU
separately. That is a bad deal when half the names contain English words.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import kenlm

from p08_saynumber.decoders import Reading, prefix_beam

LN10 = math.log(10)
UNKNOWN_WORD = -10.0            # log10 penalty, the same default as pyctcdecode
USUAL_LENGTH = 6                # letters. Longer unknown words cost more, or words would run together


def beginnings(words) -> set[str]:
    """Every beginning of every word, so that a wrong turn is noticed at once."""
    return {w[:k] for w in words for k in range(1, len(w) + 1)}


# [S9] text score = alpha * log P(word | context) + beta, once per word
class WordModel:
    def __init__(self, model: kenlm.Model, known: set[str], letters, alpha: float, beta: float,
                 unknown: float = UNKNOWN_WORD, welcome=frozenset()) -> None:
        self.welcome = welcome              # words that are never charged as unknown
        self.model, self.known, self.letters = model, known, letters
        self.alpha, self.beta, self.unknown = alpha, beta, unknown
        start = kenlm.State()
        model.BeginSentenceWrite(start)
        self.states = {(): start}                   # words so far -> model state
        self.words: dict[tuple, tuple] = {(): ((), "")}     # prefix -> (finished words, open word)

    def _split(self, prefix: tuple) -> tuple[tuple, str]:
        if prefix not in self.words:
            done, open_word = self._split(prefix[:-1])
            letter = self.letters[prefix[-1]]
            if letter == " ":
                self.words[prefix] = (done + (open_word,) if open_word else done, "")
            else:
                self.words[prefix] = (done, open_word + letter)
        return self.words[prefix]

    def _unknown(self, word: str) -> float:
        return self.alpha * LN10 * self.unknown * max(1.0, len(word) / USUAL_LENGTH)

    def _open(self, word: str) -> float:
        """The charge for a word in progress that can no longer become a known word."""
        return self._unknown(word) if word and word not in self.known else 0.0

    def _word(self, done: tuple, word: str) -> float:
        after = kenlm.State()
        score = self.alpha * LN10 * self.model.BaseScore(self.states[done], word, after) + self.beta
        self.states[done + (word,)] = after
        return score + (0.0 if word in self.model or word in self.welcome else self._unknown(word))

    def __call__(self, prefix: tuple, symbol: int) -> float:
        done, word = self._split(prefix)
        letter = self.letters[symbol]
        if letter != " ":
            return self._open(word + letter) - self._open(word)
        return self._word(done, word) - self._open(word) if word else 0.0

    def finish(self, prefix: tuple) -> float:
        """Score the last open word, then the end of the sentence."""
        done, word = self._split(prefix)
        score = self._word(done, word) - self._open(word) if word else 0.0
        state = self.states[done + (word,) if word else done]
        return score + self.alpha * LN10 * self.model.BaseScore(state, "</s>", kenlm.State())


class Progress(NamedTuple):
    banked: float                           # names finished so far
    open: tuple[tuple[float, str], ...]     # (banked before it began, letters so far)
    at_start: bool                          # a new word starts here


# [S12] pay for whole names only, and lend a part along the way
class PhraseBoost:
    def __init__(self, phrases, letters, weight: float, known_beginnings: dict | None = None) -> None:
        self.letters, self.weight = letters, weight
        self.phrases = phrases if isinstance(phrases, dict) else {p.upper() for p in phrases}
        self.beginnings = known_beginnings or self._shares()
        self.seen = {(): Progress(0.0, (), True)}

    def _shares(self) -> dict[str, float]:
        """Beginning of a name -> the largest share of any name that it spells."""
        shares: dict[str, float] = {}
        for p in self.phrases:
            for k in range(1, len(p) + 1):
                shares[p[:k]] = max(shares.get(p[:k], 0.0), k / len(p))
        return shares

    def _after(self, prefix: tuple) -> Progress:
        if prefix not in self.seen:
            self.seen[prefix] = self._step(self._after(prefix[:-1]), self.letters[prefix[-1]])
        return self.seen[prefix]

    def _step(self, was: Progress, letter: str) -> Progress:
        if letter == " ":
            if was.at_start:
                return was
            banked = self._bank(was)
            open_ = tuple((b, t + " ") for b, t in was.open if t + " " in self.beginnings)
            return Progress(banked, open_, True)
        going = was.open + (((was.banked, ""),) if was.at_start else ())
        return Progress(was.banked, tuple((b, t + letter) for b, t in going if t + letter in self.beginnings), False)

    def _bank(self, p: Progress) -> float:
        return max([p.banked] + [b + self.weight for b, t in p.open if t in self.phrases])

    def _value(self, p: Progress) -> float:
        return max([p.banked] + [b + self.weight * self.beginnings[t] for b, t in p.open])

    def __call__(self, prefix: tuple, symbol: int) -> float:
        return self._value(self._after(prefix + (symbol,))) - self._value(self._after(prefix))

    def finish(self, prefix: tuple) -> float:
        """Settle up: unfinished names pay back their loan."""
        p = self._after(prefix)
        return self._bank(p) - self._value(p)


# [S8] two opinions, added up, with several readings kept alive
def fused_beam(log_probs, scorers, beam: int = 16, prune: float = -7.0) -> list[Reading]:
    """P8's beam with several scorers, then a final score for the last word."""
    def total(prefix, symbol):
        return sum(s(prefix, symbol) for s in scorers)
    readings = prefix_beam(log_probs, beam, blank=0, scorer=total if scorers else None, prune=prune)
    ended = [Reading(r.label, r.score + sum(s.finish(r.label) for s in scorers)) for r in readings]
    return sorted(ended, key=lambda r: r.score, reverse=True)
