"""What each subcommand prints and saves.

What it is: one run_* function per subcommand. __main__ holds the flags.
Why it exists in a voice agent: every number in the deck comes from one of
these printouts.
"""
from __future__ import annotations

from dataclasses import asdict, replace

from p11_asr import cap_threads, store, study
from p11_asr.console import heading, kv, pct, span, table
from p11_asr.decoders import Settings
from p11_asr.lexicon import load as points

LABEL = {"greedy": "greedy, no language model", "beam": "beam, no language model", "lm": "beam + English 3-gram, library decoder", "our-lm": "beam + English 3-gram, our decoder",
         "hotwords": "+ hotwords, one syllable each", "safe": "+ hotwords, rare syllables only",
         "phrase": "+ whole-name boost", "lexicon-lm": "+ names added to the 3-gram",
         "both": "+ names added and boosted", "sounds": "+ sounds-like spellings (rules and voices share an author)",
         "sounds-w1": "+ the same at weight 1 (same caveat)"}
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


def run_circularity(args) -> None:
    """How many spoken test names match a sounds-like spelling exactly, by pronunciation style."""
    from p11_asr import sentences
    from p11_asr.lexicon import by_code
    from p11_asr.sounds import rule_match
    saved = {}
    for split in ("dev", "test"):
        said = [by_code()[code].name for x in sentences.load(split) for code, (kind, _) in zip(x.codes, x.said)
                if kind == "name"]
        for style in ("trained", "misread"):
            match = {n: rule_match(n, style) for n in set(said)}
            saved[f"{split}, {style}"] = {"said": len(said), "match": sum(match[n] for n in said),
                                          "different": len(match), "different_match": sum(match.values())}
    heading("Names whose TTS sound is exactly an English voice reading one of the rule's spellings")
    table(["set and pronunciation", "names said", "exact match", "share"],
          [[k, v["said"], v["match"], pct(v["match"] / v["said"])] for k, v in saved.items()])
    print("\ntrained: sounds written by hand by the author of the rules. misread: an English voice's own guess.")
    store.save("circularity", saved)
    if all((store.OUTPUT_DIR / f"{n}.json").exists() for n in ("test", "misread")):
        run_match_split(rule_match)


def run_match_split(rule_match) -> None:
    """Recall of the headline mode for names that match a rule's spelling and names that don't. No setting depends on it."""
    from p11_asr.lexicon import by_code
    settings, headline, saved = study.frozen(), store.load("settings")["headline"], {}
    for style in ("trained", "misread"):
        rows = study.chart_rows("test", headline, settings, style)
        codes = {c for r in rows for c, k in zip(r["codes"], r["kinds"]) if k == "name"}
        match = {c for c in codes if rule_match(by_code()[c].name, style)}
        saved[style] = {"match": study._recall(rows, lambda c, k: k == "name" and c in match),
                        "other": study._recall(rows, lambda c, k: k == "name" and c not in match)}
    heading("Test names right in the headline mode, by whether the sound matches a spelling. Added after the test was scored")
    table(["pronunciation", "exact match", "95% range", "no exact match", "95% range"],
          [[n] + [v for g in ("match", "other") for r in [s[g]]
                  for v in (f"{r['right']} of {r['said']}, {pct(r['rate'])}", span((r["low"], r["high"])))] for n, s in saved.items()])
    store.save("match_split", saved)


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


# [S7] our greedy decoder against the library's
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
    table(["mode", "weight", "names right", "net", "wrong points", "false alarms", "dev-clean WER"],
          [[LABEL[m], f"{p['value']:g}", pct(p["recall"]), pct(p["net"]), p["wrong_point"], p["false_alarm"], pct(p["wer"], 2)]
           for m, p in found["chosen"].items()])
    kv("\nheadline mode, chosen on dev", found["headline"])
    store.save("tune_boost", found)
    store.save("settings", {"settings": asdict(settings), "headline": found["headline"]})


# ---------------------------------------------------------------- the test, once
def net_recall(r: dict) -> float:
    """Names right, minus wrong points, minus points nobody said, over names said."""
    return (r["names"]["right"] - r["wrong_point"] - r["false_alarm"]) / r["names"]["said"]


def points_over(speech: dict, m: str) -> str:
    """What the customer pays in ordinary WER, against the library's decoder with the plain LM."""
    return f"{100 * (speech[m]['wer'] - speech['lm']['wer']):+.2f}"


def show_chart(rows: dict, speech: dict | None = None) -> None:
    """`speech` adds the cost on ordinary speech to the same row."""
    table(["mode", "names right", "95% range", "net"] + (["test-clean WER", "over library LM"] if speech else []) + ["codes", "wrong points", "false alarms", "WER", "WER, ordinary words"],
          [[LABEL[m], pct(r["names"]["rate"]), span((r["names"]["low"], r["names"]["high"])),
            pct(net_recall(r))] + ([pct(speech[m]["wer"], 2), points_over(speech, m)] if speech else []) +
           [f"{r['codes']['right']}/{r['codes']['said']}", r["wrong_point"], r["false_alarm"], pct(r["wer"]),
            pct(r["wer_ordinary"])] for m, r in rows.items()])


# [S17] every mode on test, with settings frozen on dev
def run_test(args) -> None:
    """Score each mode once. A second run needs --again, and can only repeat the frozen settings."""
    if (store.OUTPUT_DIR / "test.json").exists() and not args.again:
        raise SystemExit("The test set was scored already. --again repeats it with the same frozen settings.")
    settings, headline = study.frozen(), store.load("settings")["headline"]
    rows = study.rows_for(settings)
    chart = {k: study.chart_summary(study.chart_rows("test", m, s)) for k, (m, s) in rows.items()}
    plain = {k: study.plain_speech("test", m, s) for k, (m, s) in rows.items()}
    heading("150 invented charting sentences, 2 synthetic voices each")
    show_chart(chart, plain)
    print("\n" + TTS_NOTE)
    heading("All of LibriSpeech test-clean, same settings")
    table(["mode", "WER", "95% range", "points nobody said, per 1,000 words"],
          [[LABEL[m], pct(p["wer"], 2), f"{100 * p['low']:.1f}% to {100 * p['high']:.1f}%",
            f"{p['false_per_1000']:.2f}"] for m, p in plain.items()])
    h = chart[headline]["names"]
    kv("\nheadline mode, chosen on dev", LABEL[headline])
    kv("point names right", f"{h['right']} of {h['said']}, {pct(h['rate'])} ({span((h['low'], h['high']))})")
    store.save("test", {"headline": headline, "charting": chart, "speech": plain})


def run_fetch(args) -> None:
    """Skips what is already on disk."""
    from p11_asr.fetch import fetch, plan
    for name, source, mb in plan():
        if not args.only or name in args.only:
            print(f"{name}: {source}, about {mb} MB")
            fetch(name)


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
    settings, saved = study.frozen(), {}
    for split in ("dev", "test"):
        saved[split] = {style: {k: study.chart_summary(study.chart_rows(split, m, s, style))
                                for k, (m, s) in study.rows_for(settings).items()}
                        for style in ("trained", "misread")}
        heading(f"{split} sentences: names right, by how the voices say them")
        table(["mode", "written by hand", "net", "misread by an English voice", "net"],
              [[LABEL[m]] + [pct(v) for style in ("trained", "misread") for r in [saved[split][style][m]]
                             for v in (r["names"]["rate"], net_recall(r))] for m in saved[split]["trained"]])
    print("\nIf the first column is far higher in the sounds-like row, the rules agree with their own author.")
    print(TTS_NOTE)
    store.save("misread", saved)


# ---------------------------------------------------------------- one file, the faults, the models, the speed
def run_transcribe(args) -> None:
    from p11_asr.demo import chart_line
    from p11_asr.decoders import decode
    from p11_asr.librispeech import read
    from p11_asr.posteriors import listen
    s = Settings()
    if (store.OUTPUT_DIR / "settings.json").exists():
        s = study.frozen()
    s = s.but(**{k: getattr(args, k) for k in ("alpha", "beta", "beam", "size") if getattr(args, k) is not None})
    if args.boost is not None and args.mode in study.FIELD:
        s = s.but(**{study.FIELD[args.mode]: args.boost})
    print(chart_line(decode(listen(read(args.file)), args.mode, s)))


def run_faults(args) -> None:
    from p11_asr.faults import FAULTS
    s, saved = study.frozen(), {}
    for name in args.inject or FAULTS:
        r = FAULTS[name](s)
        heading(f"{name}: {r.symptom}")
        kv(f"without the fault, {r.unit}", f"{r.good:.3f}")
        kv("with it", f"{r.bad:.3f}")
        print(f"  without: {r.example[0].lower()[:110]}\n  with:    {r.example[1].lower()[:110]}")
        saved[name] = r._asdict()
    if not args.inject:
        store.save("faults", saved)


def run_models(args) -> None:
    """Every model trained here, on the same 1 hour of test-clean. The spec's 15% and 30% targets are for this table."""
    from p11_asr import heads, train_ctc
    from p11_asr.features import ENCODERS, sets
    from p11_asr.training import RUN_DIR, check, count_weights, load_best
    saved, every = {}, [f"head-{e}" for e in ENCODERS] + list(train_ctc.RUNS)
    trained = [n for n in every if (RUN_DIR / n / "log.json").exists()]
    if len(trained) < len(every) and not args.name:
        print("not trained, so not scored:", ", ".join(n for n in every if n not in trained))
    for name in args.name or trained:
        if name.startswith("head-"):
            model, items = load_best(name, heads.Head), heads.head_items(name[5:], "test-1h")
        else:
            model, items = load_best(name, train_ctc.SmallRecognizer), train_ctc.items(sets("test-1h"))
        saved[name] = check(model, items).as_dict() | {"weights": count_weights(model), "log": heads.log_of(name)["log"]}
    heading("1-hour subset of test-clean, greedy, no language model")
    table(["model", "trained weights", "WER", "95% range", "CER"],
          [[n, f"{s['weights']:,}", pct(s["wer"]), span((s["low"], s["high"])), pct(s["cer"])] for n, s in saved.items()])
    print("\nhead-*: the encoder is frozen and only the head was trained, on 5 hours. It is not a fine-tune.")
    store.save("models", saved)


def run_layers(args) -> None:
    from p11_asr.features import ENCODERS
    from p11_asr.heads import learned_weights
    saved = {e: learned_weights(e).tolist() for e in ENCODERS}
    heading("How much the head listens to each layer. 0 is the input to the first transformer layer")
    table(["encoder"] + [str(k) for k in range(13)], [[e] + [pct(w, 0) for w in ws] for e, ws in saved.items()])
    store.save("layers", saved)


def run_latency(args) -> None:
    from p11_asr.latency import measure
    m = measure(study.frozen(), args.repeats)
    heading(f"{m['audio_s']:.0f} s of dev-clean, {args.repeats} times, {args.threads} thread(s)")
    table(["stage", "real-time factor", "median ms", "95th percentile ms"],
          [[n, f"{s['rtf']:.3f}", f"{s['median_ms']:.0f}", f"{s['p95_ms']:.0f}"] for n, s in m["stages"].items()])
    store.save("latency", m | {"threads": args.threads})


def run_errors(args) -> None:
    """Real mistakes on the test sentences, one clip each, worst first. Needs `test` to have run."""
    if not (store.OUTPUT_DIR / "test.json").exists():
        raise SystemExit("Score the test set first.")
    rows = study.chart_rows("test", store.load("settings")["headline"], study.frozen())
    for kind, wanted in (("a wrong point was written", lambda r: r["wrong_point"]), ("a point nobody said", lambda r: r["false_alarm"]),
                         ("a name is missing or garbled", lambda r: not all(r["marks"]) and not r["wrong_point"])):
        found = sorted((r for r in rows if wanted(r)), key=lambda r: (-(r["wrong_point"] + r["false_alarm"]), r["sentence"]))
        heading(f"{kind}: {len(found)} of {len(rows)} clips")
        for r in found[:args.show]:
            print(f"  {r['sentence']:03d} {r['voice']}\n    said:  {r['said']}\n    wrote: {r['text']}")


def run_report(args) -> None:
    from p11_asr.report import write
    write()


def run_deck_data(args) -> None:
    from p11_asr import PROJECT_DIR
    from p11_asr.deck_data import write
    write(PROJECT_DIR.parents[1] / "study-track" / "assets" / "p11")


def run_owner(args) -> None:
    """A real voice on the test sentences. Only the totals are saved."""
    from pathlib import Path
    from p11_asr import owner
    from p11_asr.decoders import decode
    if args.script or not args.owner_dir:
        print("\n".join(owner.script()) if args.script else "not recorded yet. See recording_script.md.")
        return
    settings, clips = study.frozen(), owner.recordings(Path(args.owner_dir).expanduser())
    rows = {k: study.chart_summary(study.mark_rows([(line, owner.SPOKEN_ONCE) for line, _ in clips],
                                                   [decode(x, m, s) for _, x in clips]))
            for k, (m, s) in study.rows_for(settings).items()}
    heading(f"A human voice, {len(clips)} of {len(owner.script())} test sentences")
    show_chart(rows)
    store.save("owner", rows)
