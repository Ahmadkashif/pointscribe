"""What each subcommand prints and saves.

What it is: one run_* function per subcommand. __main__ holds the flags.
Why it exists in a voice agent: every number in the deck comes from one of
these printouts.
"""
from __future__ import annotations

from dataclasses import asdict, replace

from p11_asr import cap_threads, store, study
from p11_asr.console import heading, kv, pct, span, table
from p11_asr.decoders import MODES, Settings
from p11_asr.lexicon import load as points

LABEL = {"greedy": "greedy, no language model", "beam": "beam, no language model", "lm": "beam + English 4-gram",
         "hotwords": "+ hotwords, one syllable each", "safe": "+ hotwords, rare syllables only",
         "phrase": "+ whole-name boost", "lexicon-lm": "+ names added to the 4-gram",
         "both": "+ names added and boosted", "sounds": "+ sounds-like spellings"}
TIERS = (40, 120, 361)
TTS_NOTE = "Synthetic voices reading invented sentences. No human has been recorded yet."


# ---------------------------------------------------------------- setting up
def run_lexicon(args) -> None:
    from p11_asr.lexicon import shared_names, syllables
    chosen = points(args.size)
    kv("points", len(chosen))
    kv("different names", len({p.name for p in chosen}))
    kv("different syllables", len(syllables(args.size)))
    kv("names that two points share", ", ".join(sorted(shared_names())))
    table(["code", "name"], [[p.code, p.name] for p in chosen[:args.show]])


def run_sounds(args) -> None:
    from p11_asr.sounds import heard_as
    table_ = heard_as(args.size)
    kv("spellings accepted", len(table_))
    for name in args.name:
        found = [k.lower() for k, v in table_.items() if v == name.upper()]
        kv(name, f"{len(found)}: " + ", ".join(found[:12]))


def run_prepare(args) -> None:
    from p11_asr import prepare
    cap_threads(1)
    for group in args.scores or []:
        kv(f"frame scores, {group}", prepare.run_scores(group, args.part, args.parts))
    if args.encoder:
        kv(f"{args.encoder}, {args.set}", prepare.run_features(args.encoder, args.set, args.layers, args.part, args.parts))


def run_train(args) -> None:
    from p11_asr.prepare import run_training
    cap_threads(1)
    run_training(args.name, args.minutes)


# [S6] our greedy decoder against the library's
def run_parity(args) -> None:
    import numpy as np
    from pyctcdecode import build_ctcdecoder  # noqa: F401  (the library must be there for the other modes)
    from transformers import Wav2Vec2Processor
    from p11_asr.decoders import decode
    from p11_asr.fetch import model_folder
    from p11_asr.posteriors import saved
    processor = Wav2Vec2Processor.from_pretrained(model_folder("base-960h"), local_files_only=True)
    clips, same, different = study._speech("dev", args.count), 0, []
    for u in clips:
        lp = np.load(saved("dev", u.name))
        theirs, ours = processor.batch_decode(lp.argmax(-1)[None])[0], decode(lp, "greedy", Settings())
        same += theirs == ours
        different += [] if theirs == ours else [(theirs, ours)]
    kv("clips where our greedy text equals the library's", f"{same} of {len(clips)}")
    for theirs, ours in different[:3]:
        print(f"  library: {theirs}\n  ours:    {ours}")
    store.save("parity", {"same": same, "clips": len(clips)})


# ---------------------------------------------------------------- tuning, on dev only
def run_tune_lm(args) -> None:
    heading("WER on 1 hour of dev-clean. Rows are alpha, columns are beta " + " ".join(f"{b:g}" for b in study.BETAS))
    found = study.tune_lm(Settings(beam=args.beam))
    kv("best alpha and beta", f"{found['alpha']:g} and {found['beta']:g}, WER {pct(found['best'], 2)}")
    store.save("tune_lm", found)


def run_tune_boost(args) -> None:
    if (store.OUTPUT_DIR / "test.json").exists():
        raise SystemExit("The test set has been scored. The settings stay frozen.")
    lm = store.load("tune_lm")
    heading(f"Dev sentences and dev-clean, alpha {lm['alpha']:g}, beta {lm['beta']:g}")
    settings, found = study.tune_boost(Settings(alpha=lm["alpha"], beta=lm["beta"], beam=args.beam))
    heading("The best weight of each mode")
    table(["mode", "weight", "names right", "wrong points", "false alarms", "dev-clean WER"],
          [[LABEL[m], f"{p['value']:g}", pct(p["recall"]), p["wrong_point"], p["false_alarm"], pct(p["wer"], 2)]
           for m, p in found["chosen"].items()])
    kv("\nheadline mode, chosen on dev", found["headline"])
    store.save("tune_boost", found)
    store.save("settings", {"settings": asdict(settings), "headline": found["headline"]})


# ---------------------------------------------------------------- the test, once
def show_chart(rows: dict) -> None:
    table(["mode", "names right", "95% range", "codes", "wrong points", "false alarms", "WER", "WER, ordinary words"],
          [[LABEL[m], pct(r["names"]["rate"]), span((r["names"]["low"], r["names"]["high"])),
            f"{r['codes']['right']}/{r['codes']['said']}", r["wrong_point"], r["false_alarm"], pct(r["wer"]),
            pct(r["wer_ordinary"])] for m, r in rows.items()])


# [S16] every mode on test, with settings frozen on dev
def run_test(args) -> None:
    """Score each mode once. A second run needs --again, and can only repeat the frozen settings."""
    if (store.OUTPUT_DIR / "test.json").exists() and not args.again:
        raise SystemExit("The test set was scored already. --again repeats it with the same frozen settings.")
    settings, headline = study.frozen(), store.load("settings")["headline"]
    chart = {m: study.chart_summary(study.chart_rows("test", m, settings)) for m in MODES}
    plain = {m: study.plain_speech("test", m, settings) for m in MODES}
    heading("150 invented charting sentences, 2 synthetic voices each")
    show_chart(chart)
    print("\n" + TTS_NOTE)
    heading("All of LibriSpeech test-clean, same settings")
    table(["mode", "WER", "95% range", "points nobody said, per 1,000 words"],
          [[LABEL[m], pct(p["wer"], 2), f"{100 * p['low']:.1f}% to {100 * p['high']:.1f}%",
            f"{p['false_per_1000']:.2f}"] for m, p in plain.items()])
    h = chart[headline]["names"]
    kv("\nheadline mode, chosen on dev", LABEL[headline])
    kv("point names right", f"{h['right']} of {h['said']}, {pct(h['rate'])} ({span((h['low'], h['high']))})")
    store.save("test", {"headline": headline, "charting": chart, "speech": plain})


def run_sizes(args) -> None:
    """The same sentences with 40, 120 or all 361 points in the lexicon."""
    settings, headline, saved = study.frozen(), store.load("settings")["headline"], {}
    allowed = {size: {p.code for p in points(size)} for size in TIERS}
    for size in TIERS:
        rows = study.chart_rows("test", headline, replace(settings, size=size))
        inside = study._recall(rows, lambda c, k: k == "name" and c in allowed[size])
        common = study._recall(rows, lambda c, k: k == "name" and c in allowed[TIERS[0]])
        saved[size] = {"inside": inside, "common": common, "all": study.chart_summary(rows)}
    heading(f"{LABEL[headline]}, by lexicon size")
    table(["points in the lexicon", "names right, all", "names right, in the lexicon", "names right, first 40",
           "wrong points"], [[n, pct(s["all"]["names"]["rate"]), pct(s["inside"]["rate"]), pct(s["common"]["rate"]),
                              s["all"]["wrong_point"]] for n, s in saved.items()])
    store.save("sizes", saved)


def run_misread(args) -> None:
    """The same sentences, with the names said the way an English reader might guess them."""
    settings = study.frozen()
    rows = {m: study.chart_summary(study.chart_rows("test", m, settings, "misread")) for m in MODES}
    heading("Names misread by an English speaker, same sentences and voices")
    show_chart(rows)
    print("\n" + TTS_NOTE)
    store.save("misread", rows)
