"""Decoders, training parts and the freeze, on small made-up inputs. No downloads needed."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from p11_asr import commands, store, study
from p11_asr.fusion import PhraseBoost, fused_beam
from p11_asr.heads import Head, LayerProbe
from p11_asr.train_ctc import SmallRecognizer, spec_augment
from p11_asr.training import Plan, bucketed, learning_rate, Item

LETTERS = ("", " ", "A", "B", "C")


def frames(rows):
    p = np.array(rows, float)
    return np.log(p / p.sum(1, keepdims=True))


def text(best):
    return "".join(LETTERS[i] for i in best.label)


def test_boost_changes_a_close_call_and_leaves_a_clear_one():
    close = frames([[1, 1, 50, 1, 1], [1, 1, 1, 26, 24]])
    clear = frames([[1, 1, 50, 1, 1], [1, 1, 1, 90, 1]])
    boost = [PhraseBoost(["AC"], LETTERS, 1.0)]
    assert text(fused_beam(close, [], 8, -20.0)[0]) == "AB"
    assert text(fused_beam(close, boost, 8, -20.0)[0]) == "AC"
    assert text(fused_beam(clear, boost, 8, -20.0)[0]) == "AB"


def test_tuning_ignores_a_better_recall_that_costs_ordinary_words():
    a = {"recall": 0.5, "net": 0.5, "wer": 0.030, "value": 1.0}
    b = {"recall": 0.9, "net": 0.9, "wer": 0.040, "value": 5.0}
    assert study.pick([a, b], 0.030) is a


def test_tuning_ignores_a_better_recall_that_writes_more_wrong_points():
    a = {"recall": 0.76, "net": 0.70, "wer": 0.030, "value": 3.0}
    b = {"recall": 0.81, "net": 0.64, "wer": 0.030, "value": 13.0}
    assert study.pick([a, b], 0.030) is a


def test_test_set_is_scored_once(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUT_DIR", tmp_path)
    (tmp_path / "test.json").write_text("{}")
    with pytest.raises(SystemExit):
        commands.run_test(SimpleNamespace(again=False))
    with pytest.raises(SystemExit):
        commands.run_tune_boost(SimpleNamespace(beam=4))


@pytest.mark.parametrize("make,width", [(SmallRecognizer, 80), (Head, 768), (LayerProbe, 13 * 768)])
def test_padding_does_not_change_the_answer(make, width):
    torch.manual_seed(0)
    model, x = make().eval(), torch.randn(1, 40, width)
    padded = torch.cat([x, torch.zeros(1, 40, width)], 1)
    alone, n = model(x, torch.tensor([40]))
    beside, _ = model(torch.cat([padded, torch.randn(1, 80, width)]), torch.tensor([40, 80]))
    inside = int(n[0]) - 1                  # the last frame's convolution can see one padded frame
    assert torch.allclose(alone[0, :inside], beside[0, :inside], atol=0.05)


def test_spec_augment_hides_something_and_keeps_the_original():
    torch.manual_seed(1)
    x = torch.ones(400, 80)
    y = spec_augment(x)
    assert 0 < int((y == 0).sum()) < y.numel() and bool((x == 1).all())


def test_learning_rate_rises_then_falls():
    plan = Plan(steps=100)
    rates = [learning_rate(k, plan) for k in range(100)]
    assert rates.index(max(rates)) in (4, 5) and rates[-1] < 0.05 * plan.lr


def test_batches_are_the_same_every_time():
    items = [Item(str(i), "a", None, float(i % 7), "") for i in range(30)]
    a, b = (bucketed(items, 4, np.random.default_rng(3)) for _ in range(2))
    assert [[i.name for i in next(a)] for _ in range(12)] == [[i.name for i in next(b)] for _ in range(12)]


def test_a_boost_is_priced_against_its_own_decoder():
    assert [study.baseline(m) for m in ("hotwords", "lexicon-lm", "phrase", "both", "sounds")] == \
        ["lm", "lm", "our-lm", "our-lm", "our-lm"]
    assert {"lm", "our-lm", "lexicon-lm", "sounds", "sounds-w1"} <= set(study.rows_for(study.Settings()))
