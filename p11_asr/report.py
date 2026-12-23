"""Rebuild REPORT.md and the plots from saved results.

What it is: the words are in report_words.md. Every table comes from a JSON file
in outputs/, so the report can't drift from the runs.

Why it exists in a voice agent: someone else has to be able to check the
numbers without running a model.
"""
from __future__ import annotations

from p11_asr import OUTPUT_DIR, PROJECT_DIR, store
from p11_asr.commands import LABEL, net_recall, points_over
from p11_asr.console import pct, span

PACKAGE = OUTPUT_DIR.parent
CARD_ROWS = ("sounds", "sounds-w1", "our-lm", "lexicon-lm", "lm", "greedy")


def md(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head)] + rows)


def _of(r: dict) -> str:
    return f"{r['right']} of {r['said']}"


def _test_row(t: dict, m: str) -> list:
    r, speech = t["charting"][m], t["speech"]
    bold = "**" if m == t["headline"] else ""
    return [f"{bold}{LABEL[m]}{bold}", f"{bold}{pct(r['names']['rate'])}{bold} ({span((r['names']['low'], r['names']['high']))})",
            pct(net_recall(r)), r["wrong_point"], r["false_alarm"], f"{bold}{pct(speech[m]['wer'], 2)}{bold}", points_over(speech, m)]


HEAD = ["Mode", "Point names right (95% range), synthetic voices", "Net", "Wrong points", "Points nobody said",
        "WER, all of test-clean", "Points of WER over the library's LM"]


# [S17] the results card
def card() -> str:
    t = store.load("test")
    return md(HEAD, [_test_row(t, m) for m in CARD_ROWS])


def every_mode() -> str:
    t = store.load("test")
    return md(HEAD, [_test_row(t, m) for m in t["charting"]])


def details() -> str:
    t = store.load("test")["charting"]
    return md(["Mode", "Codes right", "Names in a dev sentence", "Names not in one", "WER, ordinary words", "WER, point words"],
              [[LABEL[m], _of(r["codes"]), pct(r["names_seen"]["rate"]), pct(r["names_new"]["rate"]), pct(r["wer_ordinary"]),
                pct(r["wer_points"])] for m, r in t.items()])


def dev_choice() -> str:
    t = store.load("tune_boost")
    return md(["Mode", "Best weight", "Names right", "Net", "Wrong points", "dev-clean WER"],
              [[LABEL[m], f"{p['value']:g}" if p["value"] else "none", pct(p["recall"]), pct(p["net"]), p["wrong_point"] + p["false_alarm"],
                pct(p["wer"], 2)] for m, p in t["chosen"].items()])


def styles() -> str:
    t = store.load("misread")
    rows = []
    for split in ("dev", "test"):
        for m in t[split]["trained"]:
            a, b = (t[split][s][m] for s in ("trained", "misread"))
            rows.append([split, LABEL[m], pct(a["names"]["rate"]), pct(net_recall(a)), pct(b["names"]["rate"]), pct(net_recall(b))])
    return md(["Set", "Mode", "Written by hand", "Net", "Misread", "Net"], rows)


def circularity() -> str:
    return md(["Set and pronunciation", "Names said", "Exact match with a rule's spelling", "Share"],
              [[k, v["said"], v["match"], pct(v["match"] / v["said"])] for k, v in store.load("circularity").items()])


def match_split() -> str:
    return md(["Pronunciation", "Exact match with a spelling (95% range)", "No exact match (95% range)"],
              [[n] + [f"{_of(s[g])}, {pct(s[g]['rate'])} ({span((s[g]['low'], s[g]['high']))})" for g in ("match", "other")]
               for n, s in store.load("match_split").items()])


def sizes() -> str:
    return md(["Points in the lexicon", "Names right, all", "Names right, if in the lexicon", "Names right, first 40", "Wrong points"],
              [[n, pct(s["all"]["names"]["rate"]), pct(s["inside"]["rate"]), pct(s["common"]["rate"]), s["all"]["wrong_point"]]
               for n, s in store.load("sizes").items()])


def models() -> str:
    return md(["Model", "Trained weights", "WER (95% range)", "CER"],
              [[n, f"{s['weights']:,}", f"{pct(s['wer'])} ({span((s['low'], s['high']))})", pct(s["cer"])]
               for n, s in store.load("models").items()])


def layers() -> str:
    return md(["Encoder"] + [str(k) for k in range(13)], [[e] + [pct(w, 0) for w in ws] for e, ws in store.load("layers").items()])


def faults() -> str:
    return md(["Fault", "Symptom", "Measured", "Without", "With"],
              [[n, r["symptom"], r["unit"], f"{r['good']:.3f}", f"{r['bad']:.3f}"] for n, r in store.load("faults").items()])


def latency() -> str:
    m = store.load("latency")
    return md([f"Stage, {m['threads']} thread", "Real-time factor", "Median ms", "95th percentile ms"],
              [[n, f"{s['rtf']:.3f}", f"{s['median_ms']:.0f}", f"{s['p95_ms']:.0f}"] for n, s in m["stages"].items()])


TABLES = {f.__name__: f for f in (card, every_mode, details, dev_choice, styles, circularity, match_split, sizes, models, layers, faults, latency)}


def write() -> None:
    from p11_asr import plots
    text = (PACKAGE / "report_words.md").read_text()
    for name, make in TABLES.items():
        if "{" + name + "}" in text:
            text = text.replace("{" + name + "}", make())
    (PROJECT_DIR / "REPORT.md").write_text(text)
    print("wrote REPORT.md and the plots:", ", ".join(plots.draw()))
