"""The language model scorer, the phrase boost and the edited model file, on a toy model. No downloads needed."""
import math

import kenlm
import numpy as np
import pytest

from p08_saynumber.decoders import prefix_beam
from p11_asr import lexicon_lm
from p11_asr.fusion import PhraseBoost, WordModel, beginnings, fused_beam

LETTERS = ("", " ") + tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")
WORDS = {"</s>": 0.10, "<unk>": 0.05, "HE": 0.30, "THE": 0.20, "MEN": 0.20, "SAID": 0.15}
SAID_AFTER_HE, THE_AFTER_SAID, THE_AFTER_HE_SAID, SHARE = 0.5, 0.4, 0.6, 0.05


def toy_arpa(path):
    """Six words, two pairs and one triple. The back-off weights make every context add up to 1."""
    lg = math.log10
    back = {"HE": lg((1 - SAID_AFTER_HE) / (1 - WORDS["SAID"])), "SAID": lg((1 - THE_AFTER_SAID) / (1 - WORDS["THE"])),
            "HE SAID": lg((1 - THE_AFTER_HE_SAID) / (1 - THE_AFTER_SAID))}
    ones = "".join(f"{lg(p):.6f}\t{w}\t{back.get(w, 0):.6f}\n" for w, p in WORDS.items())
    path.write_text(f"\\data\\\nngram 1=7\nngram 2=2\nngram 3=1\n\n\\1-grams:\n-99\t<s>\t0\n{ones}\n\\2-grams:\n"
                    f"{lg(SAID_AFTER_HE):.6f}\tHE SAID\t{back['HE SAID']:.6f}\n{lg(THE_AFTER_SAID):.6f}\tSAID THE\t0\n"
                    f"\n\\3-grams:\n{lg(THE_AFTER_HE_SAID):.6f}\tHE SAID THE\n\n\\end\\\n")
    return path


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(lexicon_lm, "CACHE_DIR", tmp_path)
    source = toy_arpa(tmp_path / "toy.arpa")
    return source, lexicon_lm.build(SHARE, 40, source)


def probability(model, context: str, word: str) -> float:
    state, after = kenlm.State(), kenlm.State()
    model.NullContextWrite(state)
    for w in context.split():
        model.BaseScore(state, w, after)
        state, after = after, kenlm.State()
    return 10 ** model.BaseScore(state, word, after)


def total(path, context: str) -> float:
    model = kenlm.Model(str(path))
    return sum(probability(model, context, w) for w in lexicon_lm.vocabulary(path) if w != "<s>")


@pytest.mark.parametrize("context", ["", "HE", "TAI", "MEN", "HE SAID", "TAI CHONG", "ZU SAN"])
def test_new_model_still_adds_up_to_one(toy, context):
    assert total(toy[0], "HE") == pytest.approx(1, abs=1e-3)         # the toy itself is sound
    assert total(toy[1], context) == pytest.approx(1, abs=0.02)


def test_new_model_knows_names_and_barely_moves_old_words(toy):
    old, new = (kenlm.Model(str(p)) for p in toy)
    assert probability(old, "TAI", "CHONG") < 0.06       # an unknown word
    assert probability(new, "TAI", "CHONG") > 0.2         # one of a few names that start with TAI
    assert probability(new, "HE", "SAID") == pytest.approx(probability(old, "HE", "SAID"), rel=0.1)


def made_up(text: str, sure: float, seed: int = 0) -> np.ndarray:
    rng, rows = np.random.default_rng(seed), []
    for c in text:
        for s in (LETTERS.index(c), 0):
            p = rng.dirichlet(np.ones(len(LETTERS))) * (1 - sure)
            p[s] += sure
            rows.append(p)
    return np.log(np.array(rows))


def spelled(reading) -> str:
    return " ".join("".join(LETTERS[i] for i in reading.label).split())


def test_without_scorers_it_is_the_beam_of_p8():
    lp = made_up("HE SAID", 0.4)
    ours, p8 = fused_beam(lp, [], 16), prefix_beam(lp, 16, blank=0, prune=-7.0)
    assert [r.label for r in ours] == [r.label for r in p8]
    assert [r.score for r in ours] == pytest.approx([r.score for r in p8])


@pytest.mark.parametrize("text", ["HE SAID THE MEN", "THE MEN SAID HE", "HE SAID"])
def test_fusion_agrees_with_the_library_on_short_examples(toy, text):
    """No space in the last frames: there, the library charges the empty word after it as an unknown word, and keeps
    that charge for every reading with the same text."""
    from pyctcdecode import build_ctcdecoder
    words = [w for w in WORDS if w.isalpha()]
    library = build_ctcdecoder(list(LETTERS), str(toy[0]), words, alpha=0.5, beta=1.0)
    for seed in range(5):
        lp = made_up(text, 0.55, seed)
        lp[-2:, LETTERS.index(" ")] = -20.0
        ours = WordModel(kenlm.Model(str(toy[0])), beginnings(words), LETTERS, 0.5, 1.0)
        assert spelled(fused_beam(lp, [ours], 64, -7.0)[0]) == library.decode(lp, beam_width=64, token_min_logp=-7.0)


def paid(boost, text: str) -> float:
    """Everything the boost pays for a finished text."""
    prefix, sum_ = (), 0.0
    for c in text:
        sum_ += boost(prefix, LETTERS.index(c))
        prefix += (LETTERS.index(c),)
    return sum_ + boost.finish(prefix)


def test_boost_pays_for_whole_names_only():
    boost = PhraseBoost(["HE GU", "TAI CHONG"], LETTERS, 8.0)
    assert paid(boost, "HE GU") == pytest.approx(8)
    assert paid(boost, "HE GU AND TAI CHONG") == pytest.approx(16)
    for text in ("HE", "HE SAID", "THE GU", "HE GUN", "TAI CHON"):
        assert paid(boost, text) == pytest.approx(0), text
