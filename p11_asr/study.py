"""Score every decoding mode on the two questions that matter.

What it is: point-name recall on charting sentences, and word error rate on
LibriSpeech with the same settings. The first shows what boosting buys. The
second shows what it costs.

The settings are tuned on dev data and frozen in outputs/settings.json. The mode
for the headline is chosen there too, before any test clip is scored:

    the highest net recall on the dev sentences, among modes and weights that
    don't raise dev-clean WER by more than 0.1 points over the same decoder
    with the plain LM and no boost. Two decoders are used here, the library's
    and ours, and they differ by about 0.12 points before any boost.

Net recall is names right, minus points written that nobody said, over names
said. A garbled name gets corrected. A wrong point that looks right may not be.

Why it exists in a voice agent: a boost weight that is picked on the test set
looks great once.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha1

import numpy as np

from p11_asr import CACHE_DIR, librispeech, sentences, store
from p11_asr.decoders import MODES, Settings, decode
from p11_asr.eval import Normalizer, align, basic, interval, score
from p11_asr.points import compare, false_alarms, find
from p11_asr.posteriors import saved
from p11_asr.speak import voices_for

ALLOWED_WER_RISE = 0.001            # 0.1 points of WER on dev-clean
OUR_BEAM = ("our-lm", "phrase", "both", "sounds")
LIGHT_SOUNDS = "sounds-w1"          # a second row for the sounds mode, at weight 1
ALPHAS = tuple(np.arange(0.0, 2.01, 0.25))
BETAS = tuple(np.arange(-1.0, 3.01, 0.5))
WEIGHTS = {"hotwords": (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0), "safe": (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0),
           "phrase": (2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0), "both": (2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0),
           "sounds": (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0)}
SHARES = (1e-4, 1e-3, 1e-2, 5e-2)
FIELD = {"hotwords": "hotword_weight", "safe": "safe_weight", "phrase": "phrase_weight", "both": "both_weight",
         "sounds": "sounds_weight"}


# ---------------------------------------------------------------- decode a whole set, once per setting
def _load_scores(group: str, name: str) -> np.ndarray:
    file = saved(group, name)
    if not file.exists():
        raise FileNotFoundError(f"frame scores for {group}. Run: ./vl -m p11_asr prepare --scores {group}")
    return np.load(file)


def _used(mode: str, s: Settings) -> dict:
    """Only the settings that this mode reads, so that nothing is decoded twice."""
    keys = {"greedy": (), "beam": ("beam",), "lm": ("alpha", "beta", "beam"),
            "lexicon-lm": ("alpha", "beta", "beam", "share", "size"),
            "both": ("alpha", "beta", "beam", "share", "size", "both_weight")}
    names = keys.get(mode) or (() if mode == "greedy" else ("alpha", "beta", "beam", "size", FIELD.get(mode)))
    return {k: v for k, v in asdict(s).items() if k in names}


def decode_set(group: str, names: list[str], mode: str, s: Settings) -> list[str]:
    """Texts for these clips, from disk if this exact setting ran before."""
    key = json.dumps([group, mode, _used(mode, s), names], default=float)
    file = CACHE_DIR / "texts" / group / f"{mode}_{sha1(key.encode()).hexdigest()[:16]}.json"
    if not file.exists():
        texts = [decode(_load_scores(group, n), mode, s) for n in names]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(texts))
    return json.loads(file.read_text())


# ---------------------------------------------------------------- LibriSpeech
@lru_cache(maxsize=None)
def _speech(group: str, count: int = 0) -> tuple:
    u = librispeech.subset("dev-clean") if group == "dev" else librispeech.load("test-clean")
    return tuple(u[:: max(1, len(u) // count)] if count else u)


@lru_cache(maxsize=1)
def _whisper() -> Normalizer:
    return Normalizer("whisper")


def plain_speech(group: str, mode: str, s: Settings, count: int = 0) -> dict:
    """WER on audiobooks, and points that nobody said. group is "dev" or "test"."""
    u = _speech(group, count)
    texts = decode_set(group, [x.name for x in u], mode, s)
    refs = [x.text for x in u]
    out = score(refs, texts, [x.speaker for x in u], _whisper()).as_dict()
    alarms = sum(false_alarms(r, t) for r, t in zip(refs, texts))
    words = sum(len(r.split()) for r in refs)
    return out | {"false_alarms": alarms, "false_per_1000": 1000 * alarms / words}


# ---------------------------------------------------------------- charting sentences
def _word_errors(sentence, text: str) -> tuple[np.ndarray, np.ndarray]:
    """(errors, words) for ordinary words and for point words. Extra words count as ordinary."""
    ref = basic(sentence.text)
    inside = {k for f in find(ref) for k in range(f.start, f.end)}
    errors, words, k = np.zeros(2), np.zeros(2), 0
    for kind, _, _ in align(ref, basic(text)):
        point = kind != "extra" and k in inside
        errors[int(point)] += kind != "ok"
        if kind != "extra":
            words[int(point)] += 1
            k += 1
    return errors, words


def chart_rows(split: str, mode: str, s: Settings, style: str = "trained") -> list[dict]:
    """One row per clip: what was said, what was written, and each point right or wrong."""
    group = f"charting-{split}" + ("" if style == "trained" else f"-{style}")
    clips = [(x, v) for x in sentences.load(split) for v in voices_for(x, split)]
    texts = decode_set(group, [f"{x.number:03d}_{v}" for x, v in clips], mode, s)
    return mark_rows(clips, texts)


def mark_rows(clips, texts: list[str]) -> list[dict]:
    """clips is a list of (sentence, voice)."""
    rows = []
    for (x, voice), text in zip(clips, texts):
        tally, marks = compare(list(x.said), text)
        errors, words = _word_errors(x, text)
        rows.append({"sentence": x.number, "voice": voice, "said": x.text, "text": text.lower(), "codes": x.codes,
                     "kinds": [k for k, _ in x.said], "marks": marks, "wrong_point": tally.wrong_point,
                     "false_alarm": 0 if x.extra else tally.false_alarm, "extra": x.extra,
                     "extra_as_other": tally.false_alarm if x.extra else 0,
                     "extra_right": bool(x.extra) and x.extra.replace(" ", "") in basic(text).replace(" ", ""),
                     "errors": errors.tolist(), "words": words.tolist()})
    return rows


def _recall(rows, keep=lambda code, kind: True) -> dict:
    """Share of spoken points written correctly. The range redraws sentences."""
    right = [sum(m for m, c, k in zip(r["marks"], r["codes"], r["kinds"]) if keep(c, k)) for r in rows]
    said = [sum(keep(c, k) for c, k in zip(r["codes"], r["kinds"])) for r in rows]
    low, high = interval(right, said, [r["sentence"] for r in rows])
    return {"right": sum(right), "said": sum(said), "rate": sum(right) / max(1, sum(said)), "low": low, "high": high}


def chart_summary(rows: list[dict]) -> dict:
    """The charting numbers for one mode."""
    in_dev = {c for x in sentences.load("dev") for c in x.codes}
    errors, words = (np.sum([r[k] for r in rows], axis=0) for k in ("errors", "words"))
    names = _recall(rows, lambda c, k: k == "name")
    return {"names": names, "codes": _recall(rows, lambda c, k: k == "code"),
            "names_new": _recall(rows, lambda c, k: k == "name" and c not in in_dev),
            "names_seen": _recall(rows, lambda c, k: k == "name" and c in in_dev),
            "wrong_point": sum(r["wrong_point"] for r in rows), "false_alarm": sum(r["false_alarm"] for r in rows),
            "extra_said": sum(bool(r["extra"]) for r in rows), "extra_right": sum(r["extra_right"] for r in rows),
            "extra_as_other": sum(r["extra_as_other"] for r in rows),
            "wer": float(errors.sum() / words.sum()), "wer_ordinary": float(errors[0] / words[0]),
            "wer_points": float(errors[1] / words[1]), "clips": len(rows)}


# ---------------------------------------------------------------- tuning, on dev data only
# [S9] every pair of alpha and beta on dev-clean
def tune_lm(s: Settings, alphas=ALPHAS, betas=BETAS, count: int = 0, say=print) -> dict:
    grid = []
    for a in alphas:
        row = [plain_speech("dev", "lm", s.but(alpha=float(a), beta=float(b)), count)["wer"] for b in betas]
        grid.append(row)
        say(f"alpha {a:4.2f}  " + "  ".join(f"{100 * w:5.2f}" for w in row), flush=True)
    i, j = np.unravel_index(np.argmin(grid), (len(alphas), len(betas)))
    return {"alphas": [float(a) for a in alphas], "betas": [float(b) for b in betas], "wer": grid,
            "alpha": float(alphas[i]), "beta": float(betas[j]), "best": grid[i][j]}


def rows_for(s: Settings) -> dict[str, tuple[str, Settings]]:
    """Every row of the results tables: name -> (mode, settings)."""
    return {m: (m, s) for m in MODES} | {LIGHT_SOUNDS: ("sounds", s.but(sounds_weight=1.0))}


def baseline(mode: str) -> str:
    """The same decoder with no boost."""
    return "our-lm" if mode in OUR_BEAM else "lm"


def _dev_point(mode: str, s: Settings) -> dict:
    chart, plain = chart_summary(chart_rows("dev", mode, s)), plain_speech("dev", mode, s)
    names, wrong = chart["names"], chart["wrong_point"] + chart["false_alarm"]
    return {"recall": names["rate"], "net": (names["right"] - wrong) / names["said"], "wrong_point": chart["wrong_point"], "chart_wer": chart["wer"],
            "false_alarm": chart["false_alarm"], "wer": plain["wer"], "false_per_1000": plain["false_per_1000"]}


def pick(points: list[dict], plain_wer: float) -> dict:
    """Highest net recall among the settings that keep the ordinary WER. Ties go to the lower WER, then the lower weight."""
    allowed = [p for p in points if p["wer"] <= plain_wer + ALLOWED_WER_RISE]
    return max(allowed or [min(points, key=lambda p: p["wer"])], key=lambda p: (p["net"], -p["wer"], -p["value"]))


# [S15] raise the weight, watch both numbers
def tune_boost(s: Settings, say=print) -> tuple[Settings, dict]:
    """Sweep every boost weight on dev, freeze the best of each, then choose the headline mode."""
    saved_curves = {}
    plain = {m: _dev_point(m, s) for m in ("lm", "our-lm")}
    chosen = {m: p | {"value": 0.0} for m, p in plain.items()}
    for mode, field, values in [("hotwords", FIELD["hotwords"], WEIGHTS["hotwords"]),
                                ("safe", FIELD["safe"], WEIGHTS["safe"]),
                                ("phrase", FIELD["phrase"], WEIGHTS["phrase"]), ("lexicon-lm", "share", SHARES),
                                ("both", FIELD["both"], WEIGHTS["both"]),
                                ("sounds", FIELD["sounds"], WEIGHTS["sounds"])]:
        curve = []
        for v in values:
            curve.append(_dev_point(mode, s.but(**{field: v})) | {"value": v})
            p = curve[-1]
            say(f"{mode:<11} {v:8g}  recall {100 * p['recall']:5.1f}%  net {100 * p['net']:5.1f}%  dev-clean WER {100 * p['wer']:5.2f}%"
                f"  wrong points {p['wrong_point']:3d}", flush=True)
        saved_curves[mode], chosen[mode] = curve, pick(curve, plain[baseline(mode)]["wer"])
        s = s.but(**{field: chosen[mode]["value"]})
    allowed = {m: p for m, p in chosen.items() if p["wer"] <= plain[baseline(m)]["wer"] + ALLOWED_WER_RISE}
    headline = max(allowed, key=lambda m: (allowed[m]["net"], -allowed[m]["wer"]))
    return s, {"plain": plain, "curves": saved_curves, "chosen": chosen, "headline": headline}


def frozen() -> Settings:
    """The settings that the tuning saved. Every test score uses these."""
    return Settings(**store.load("settings")["settings"])


assert set(FIELD) < set(MODES)
