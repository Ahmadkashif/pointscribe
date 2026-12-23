"""Seven mistakes, each switched on by name, each with the symptom it causes.

What it is: every fault takes something that works and breaks one thing. Six use
dev clips or made-up text. `leak` puts the frozen test sentences into a throwaway
boost list, scores that list only, and never saves it as a setting.

Why it exists in a voice agent: these are the mistakes that look like a bad
model and are not.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from p11_asr import study
from p11_asr.decoders import Settings, decode, greedy_text
from p11_asr.eval import score
from p11_asr.posteriors import letters, letters_only, listen, vocabulary

PLAIN = ("HE SAID THE MEN WERE COLD", "THE MEN WAITED FOR YOU ALL DAY")
N_CLIPS = 40
TOO_HIGH = 40.0                 # a boost weight far above the tuned ones


class Result(NamedTuple):
    symptom: str
    good: float
    bad: float
    unit: str
    example: tuple[str, str]        # (without the fault, with it)


# ---------------------------------------------------------------- helpers
def soft_scores(text: str, sure: float = 0.55, seed: int = 0) -> np.ndarray:
    """Made-up frame scores for a sentence, over all 32 symbols, from a network that is only half sure."""
    rng, symbols = np.random.default_rng(seed), vocabulary()
    rows = []
    for c in text:
        for s in (symbols.index(c), symbols.index("")):
            p = rng.dirichlet(np.full(len(symbols), 0.3)) * (1 - sure)
            p[s] += sure
            rows.append(p)
    return np.log(np.array(rows) + 1e-9)


def _dev_clips(count: int = N_CLIPS):
    clips = study._speech("dev", count)
    return clips, [np.load(study.saved("dev", u.name)) for u in clips]


def _wer(refs, texts, normalize=None) -> float:
    return score(refs, texts, normalize=normalize).wer


# ---------------------------------------------------------------- the faults
def split_hotwords(s: Settings) -> Result:
    """Each syllable is a hotword, so HE and MEN are paid for in ordinary sentences."""
    scores = [soft_scores(t) for t in PLAIN]
    good, bad = ([decode(x, m, s.but(hotword_weight=10.0, phrase_weight=10.0)) for x in scores]
                 for m in ("phrase", "hotwords"))
    return Result("ordinary words turn into syllables of point names", _wer(PLAIN, good), _wer(PLAIN, bad), "WER",
                  (good[0], bad[0]))


def boost_too_high(s: Settings) -> Result:
    clips, scores = _dev_clips()
    out = [[decode(x, "sounds", s.but(sounds_weight=w)) for x in scores] for w in (s.sounds_weight, TOO_HIGH)]
    good, bad = ([study.false_alarms(u.text, t) for u, t in zip(clips, texts)] for texts in out)
    k = int(np.argmax(np.subtract(bad, good)))
    return Result("points appear that nobody said", sum(good), sum(bad), "points nobody said", (out[0][k], out[1][k]))


def unknown_words(s: Settings) -> Result:
    """The big model has never seen QI. Adding the names to it removes the charge."""
    import kenlm
    from p11_asr import BIG_LM
    from p11_asr.lexicon_lm import build
    old, new = kenlm.Model(str(BIG_LM)), kenlm.Model(str(build(s.share, s.size)))
    text = "NEEDLED QI MEN"
    return Result("a name costs so much that another word wins", new.score(text, eos=False),
                  old.score(text, eos=False), "log10 probability of 'NEEDLED QI MEN'", (text, text))


def no_normalizer(s: Settings) -> Result:
    ref, hyp = "Needled Tai Chong, and he slept well.", "NEEDLED TAI CHONG AND HE SLEPT WELL"
    from p11_asr.eval import Normalizer
    return Result("commas and capitals count as errors", _wer([ref], [hyp], Normalizer("basic")),
                  _wer([ref], [hyp], Normalizer("none")), "WER", (ref, hyp))


def wrong_blank(s: Settings) -> Result:
    """The space is dropped as if it were the blank, and the blank is written as a space."""
    clips, scores = _dev_clips()
    blank, space = vocabulary().index(""), vocabulary().index(" ")
    swap = np.arange(len(vocabulary()))
    swap[[blank, space]] = space, blank
    good, bad = [greedy_text(x) for x in scores], [greedy_text(x[:, swap]) for x in scores]
    refs = [u.text for u in clips]
    return Result("words fall apart into letters", _wer(refs, good), _wer(refs, bad), "WER", (good[0], bad[0]))


def leak(s: Settings) -> Result:
    """The names model, plus a boost for every whole test sentence. It looks like progress."""
    from p11_asr import sentences
    from p11_asr.fusion import PhraseBoost, WordModel, beginnings, fused_beam
    from p11_asr.lexicon_lm import build, vocabulary as lm_words
    import kenlm
    path = build(s.share, s.size)
    known, model = beginnings(lm_words(path)), kenlm.Model(str(path))
    lines = [x.text.replace(",", "").upper() for x in sentences.load("test")[:N_CLIPS]]
    clips = [(x, v) for x in sentences.load("test")[:N_CLIPS] for v in study.voices_for(x, "test")[:1]]
    out = []
    for secret in ([], lines):
        texts = []
        for x, voice in clips:
            lp = letters_only(np.load(study.saved("charting-test", f"{x.number:03d}_{voice}")))
            scorers = [WordModel(model, known, letters(), s.alpha, s.beta)]
            scorers += [PhraseBoost(secret, letters(), TOO_HIGH)] if secret else []
            best = fused_beam(lp, scorers, s.beam)[0]
            texts.append(" ".join("".join(letters()[i] for i in best.label).split()))
        out.append(texts)
    refs = [x.text for x, _ in clips]
    from p11_asr.eval import Normalizer
    good, bad = (_wer(refs, t, Normalizer("basic")) for t in out)
    k = next((i for i, (a, b) in enumerate(zip(*out)) if a != b), 0)
    return Result("the score improves, and means nothing", good, bad, "WER", (out[0][k], out[1][k]))


def unscaled_audio(s: Settings) -> Result:
    """The model was trained on clips scaled to the same loudness. A quiet clip without scaling is new to it."""
    from p11_asr.librispeech import read
    clips = study._speech("dev", N_CLIPS)[:12]
    quiet = [0.02 * read(u.path) for u in clips]
    good, bad = ([greedy_text(listen(x, scaled)) for x in quiet] for scaled in (True, False))
    refs = [u.text for u in clips]
    return Result("quiet recordings lose words", _wer(refs, good), _wer(refs, bad), "WER", (good[0], bad[0]))


# [S23] the menu
FAULTS: dict[str, Callable[[Settings], Result]] = {
    "split-hotwords": split_hotwords, "boost-too-high": boost_too_high, "unknown-words": unknown_words,
    "no-normalizer": no_normalizer, "wrong-blank": wrong_blank, "leak": leak, "unscaled-audio": unscaled_audio}
