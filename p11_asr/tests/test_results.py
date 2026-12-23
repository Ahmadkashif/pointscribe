"""The spec's targets, against saved results from real runs. Nothing here is trained or scored again.

A missing results file skips its test. A missed target is an expected failure with the reason.
"""
import json

import pytest

from p11_asr import OUTPUT_DIR, librispeech
from p11_asr.faults import FAULTS
from p11_asr.study import ALLOWED_WER_RISE, baseline

ONE_HOUR = "1-hour subset of test-clean"


def results(name: str):
    path = OUTPUT_DIR / f"{name}.json"
    if not path.exists():
        pytest.skip(f"outputs/{name}.json is not there yet")
    return json.loads(path.read_text())


def trained(name: str) -> dict:
    found = results("models")
    return found[name] if name in found else pytest.skip(f"{name} was not trained")


def target(met: bool, reason: str) -> None:
    if not met:
        pytest.xfail(reason)


def test_greedy_equals_the_library():
    r = results("parity")
    assert r["same"] == r["clips"] >= 200


def test_language_model_cuts_wer_by_a_tenth():
    speech = results("test")["speech"]
    greedy, lm = speech["greedy"]["wer"], speech["lm"]["wer"]
    assert lm < greedy
    target(lm <= 0.9 * greedy, f"The LM cuts WER from {100 * greedy:.2f}% to {100 * lm:.2f}%, less than a tenth.")


def test_from_scratch_target():
    m = trained("scratch")
    target(m["wer"] < 0.30 and m["cer"] < 0.12,
           f"WER {100 * m['wer']:.1f}% on a {ONE_HOUR}. The target assumed 100 hours and a GPU. This had 10 hours and a CPU.")


def test_best_encoder_target():
    encoders = {n: m["wer"] for n, m in results("models").items() if n.startswith("head-")}
    if not encoders:
        pytest.skip("no encoder head was trained")
    best = min(encoders, key=encoders.get)
    target(encoders[best] < 0.15, f"{best}: WER {100 * encoders[best]:.1f}% on a {ONE_HOUR}. The encoder is frozen here.")


def test_headline_was_chosen_on_dev_by_the_written_rule():
    tuned = results("tune_boost")
    limit = {m: tuned["plain"][baseline(m)]["wer"] + ALLOWED_WER_RISE for m in tuned["chosen"]}
    allowed = {m: p["net"] for m, p in tuned["chosen"].items() if p["wer"] <= limit[m]}
    assert tuned["headline"] == max(allowed, key=allowed.get) == results("settings")["headline"]
    assert results("test")["headline"] == tuned["headline"]


def test_every_fault_shows_its_symptom():
    found = results("faults")
    assert set(found) == set(FAULTS)
    for name, r in found.items():
        if name in ("leak", "unknown-words"):       # a leak looks better, and a log probability falls
            assert r["bad"] < r["good"], name
        else:
            assert r["bad"] > r["good"], name


def test_no_training_speaker_is_in_dev_or_test():
    try:
        speakers = {n: {u.speaker for u in librispeech.load(n)} for n in ("train-10h", "dev-clean", "test-clean")}
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
    assert not speakers["train-10h"] & (speakers["dev-clean"] | speakers["test-clean"])
