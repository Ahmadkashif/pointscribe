"""Write the data and audio behind the deck's widgets.

What it is: one JavaScript file with real frame scores, decoded texts, tuning
curves and result tables, plus a few short WAV files of synthetic speech.

Why it exists in a voice agent: the deck moves real numbers from this build, not
made-up ones.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from p11_asr import BIG_LM, demo, store, study
from p11_asr.decoders import MODES, _known, _kenlm, decode
from p11_asr.fusion import WordModel, fused_beam
from p11_asr.lexicon import load, syllables
from p11_asr.lexicon_lm import vocabulary
from p11_asr.points import compare
from p11_asr.posteriors import letters, letters_only
from p11_asr.sentences import parse
from p11_asr.sounds import heard_as

VOICE = "af_sarah"
LINES = {"chart": demo.SENTENCE, "ordinary": demo.ORDINARY, "risky": demo.RISKY}
BEAMS = (1, 2, 4, 8, 16, 32, 64)
WEIGHTS = (0, 1, 2, 4, 6, 8, 10, 15, 20, 30, 40)
FRAMES_SHOWN = 150              # 3 s, "Needled Tai Chong, Qi Men"
COMMON_WORDS = 1500
SPELLINGS_SHOWN = 14
BOOSTED = {"hotwords": "hotword_weight", "phrase": "phrase_weight", "sounds": "sounds_weight"}


def _round(values, places: int = 3) -> list:
    return np.round(np.asarray(values, dtype=float), places).tolist()


def _written(line: str, text: str) -> dict:
    sentence = parse(line)
    return {"text": text.lower(), "marks": [int(m) for m in compare(list(sentence.said), text)[1]]}


def _example(line: str, scores: np.ndarray, s) -> dict:
    from p11_asr.lexicon import by_code
    sentence = parse(line)
    boosts = {m: {str(w): _written(line, decode(scores, m, s.but(**{field: float(w)}))) for w in WEIGHTS}
              for m, field in BOOSTED.items()}
    return {"said": sentence.text, "names": [by_code()[c].name for c in sentence.codes],
            "modes": {m: _written(line, decode(scores, m, s)) for m in MODES}, "boosts": boosts}


def _beam_widths(scores: np.ndarray, s) -> dict:
    """The best four texts at each width, with the plain language model."""
    out = {}
    for width in BEAMS:
        scorer = WordModel(_kenlm(BIG_LM), _known(BIG_LM), letters(), s.alpha, s.beta)
        best = {}
        for r in fused_beam(letters_only(scores), [scorer], width):
            best.setdefault(" ".join("".join(letters()[i] for i in r.label).split()).lower(), round(r.score, 2))
        out[str(width)] = list(best.items())[:4]
    return out


def _vocabulary() -> dict:
    """log10 P(word) of common words and of every syllable. A syllable the model lacks is null."""
    known = vocabulary(BIG_LM)
    common = sorted((w for w in known if w.isalpha()), key=known.get, reverse=True)[:COMMON_WORDS]
    words = {w.lower(): round(known[w], 2) for w in common}
    return words | {s: round(known[s.upper()], 2) if s.upper() in known else None for s in syllables()}


def _spellings() -> dict:
    out: dict[str, list] = {}
    for k, v in heard_as().items():
        out.setdefault(v.title(), []).append(k.lower())
    return {p.name: [len(out[p.name]), out[p.name][:SPELLINGS_SHOWN]] for p in load(40)}


def _curves(models: dict) -> dict:
    return {n: {k: m[k] for k in ("wer", "low", "high", "cer", "weights")} |
            {"log": [[p["step"], round(p["cer"], 4), round(p["wer"], 4)] for p in m["log"]]} for n, m in models.items()}


def write(out: Path) -> None:
    (out / "audio").mkdir(parents=True, exist_ok=True)
    s, clips, scores = study.frozen(), {}, {}
    for name, line in LINES.items():
        path, scores[name] = demo._record(line, VOICE)
        shutil.copy(path, out / "audio" / f"{name}.wav")
        clips[name] = _example(line, scores[name], s)
    test = store.load("test")
    data = {
        "letters": ["blank", "space"] + list(letters()[2:]), "clips": clips,
        "probs": _round(np.exp(letters_only(scores["chart"])[:FRAMES_SHOWN]), 2), "beams": _beam_widths(scores["chart"], s),
        "grid": store.load("tune_lm"), "tune": store.load("tune_boost"), "words": _vocabulary(), "spellings": _spellings(),
        "names": sorted({p.name.lower() for p in load()}),
        "test": {m: {"names": r["names"], "wrong": r["wrong_point"], "alarm": r["false_alarm"], "wer": test["speech"][m]["wer"]}
                 for m, r in test["charting"].items()},
        "sizes": {n: [v["inside"]["rate"], v["common"]["rate"], v["all"]["names"]["rate"], v["all"]["wrong_point"]]
                  for n, v in store.load("sizes").items()},
        "models": _curves(store.load("models")), "layers": {k: _round(v) for k, v in store.load("layers").items()},
        "faults": store.load("faults"),
    }
    (out / "data.js").write_text("/* Written by ./vl -m p11_asr deck-data. */\nwindow.P11="
                                 + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1000:.0f} KB and {len(LINES)} clips")
