"""Command line for P11 Real ASR (Pointscribe).

    ./vl -m p11_asr demo                      one sentence, five decoders, with sound
    ./vl -m p11_asr prepare --scores dev      run the recognizer once per clip
    ./vl -m p11_asr tune-lm                   choose alpha and beta on dev
    ./vl -m p11_asr tune-boost                choose the weights and the headline mode on dev
    ./vl -m p11_asr test                      score the test set, once
    ./vl -m p11_asr <subcommand> -h

Every knob is a flag here.
"""
from __future__ import annotations

import argparse
import contextlib
import re
import sys

from p11_asr import OUTPUT_DIR, PROJECT_DIR, cap_threads, commands as c
from p11_asr.decoders import MODES
from p11_asr.faults import FAULTS
from p11_asr.features import ENCODERS
from p11_asr.fetch import plan
from p11_asr.finetune_ssl import finetune
from p11_asr.prepare import SCORE_SETS

LOCAL_PATH = re.compile(re.escape(str(PROJECT_DIR.parent)) + r"/")
# Everything the deck shows, in order. `all` saves each printout to outputs/<name>.txt.
ALL_RUNS = [
    ("lexicon", ["lexicon"]), ("sounds", ["sounds"]), ("circularity", ["circularity"]), ("parity", ["parity"]), ("faults", ["faults"]),
    ("models", ["models"]), ("layers", ["layers"]), ("finetune_smoke", ["finetune", "--smoke"]), ("demo", ["demo", "--no-pause", "--no-play"])]
# Run once, by name: `all --only tune-lm`. Tuning uses dev data only, and `test` runs after it is frozen.
ONE_TIME_RUNS = [(n, [n]) for n in ("tune-lm", "tune-boost", "test", "errors", "sizes", "misread", "latency")]
FEATURE_SETS = ("train-1h", "train-5h", "train-10h", "dev", "test-1h")


class Tee:
    """Print to the screen and to a file, without this computer's folder names."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(LOCAL_PATH.sub("", text))

    def flush(self) -> None:
        for s in self.streams:
            s.flush()

    def isatty(self) -> bool:
        return False


def run_all(args) -> None:
    for name, argv in ALL_RUNS + [r for r in ONE_TIME_RUNS if r[0] in (args.only or [])]:
        if args.only and name not in args.only:
            continue
        OUTPUT_DIR.mkdir(exist_ok=True)
        with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print("$ ./vl -m p11_asr " + " ".join(argv))
            main(argv)


def add_setup(sub) -> None:
    p = sub.add_parser("lexicon", help="the 361 points")
    p.add_argument("--size", type=int, choices=c.TIERS, default=361)
    p.add_argument("--show", type=int, default=10)
    p.set_defaults(run=c.run_lexicon)
    p = sub.add_parser("sounds", help="the sounds-like spellings of a name")
    p.add_argument("name", nargs="*", default=["Zhong Fu", "Feng Long", "Bai Hui"])
    p.add_argument("--size", type=int, choices=c.TIERS, default=361)
    p.set_defaults(run=c.run_sounds)
    sub.add_parser("circularity", help="how often the voices say a name just as the spelling rules expect").set_defaults(
        run=c.run_circularity)
    p = sub.add_parser("fetch", help="download the models, voices and training sets, about 2 GB")
    p.add_argument("--only", nargs="*", choices=[name for name, _, _ in plan()])
    p.set_defaults(run=c.run_fetch)
    p = sub.add_parser("prepare", help="slow jobs, safe to stop and start again")
    p.add_argument("--scores", nargs="*", choices=SCORE_SETS, help="frame scores of the pretrained recognizer")
    p.add_argument("--encoder", choices=ENCODERS)
    p.add_argument("--set", choices=FEATURE_SETS, default="train-1h")
    p.add_argument("--layers", action="store_true", help="keep all 13 layers, not the learned mix")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.set_defaults(run=c.run_prepare)
    p = sub.add_parser("train", help="train one model, or go on with a stopped run")
    p.add_argument("name", help="scratch, scratch-plain, scratch-specaug, probe-<encoder> or head-<encoder>")
    p.add_argument("--minutes", type=float, default=20.0, help="stop and save after this long")
    p.set_defaults(run=c.run_train)
    p = sub.add_parser("finetune", help="the full fine-tune, for a GPU. --smoke runs a few steps here")
    p.add_argument("--encoder", choices=ENCODERS, default="wav2vec2")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int)
    p.set_defaults(run=lambda a: finetune(a.encoder, a.smoke, a.steps))
    p = sub.add_parser("parity", help="our greedy decoder against the library's")
    p.add_argument("--count", type=int, default=200)
    p.set_defaults(run=c.run_parity)


def add_study(sub) -> None:
    for name, run, text in (("tune-lm", c.run_tune_lm, "alpha and beta on dev-clean"),
                            ("tune-boost", c.run_tune_boost, "every boost weight on dev, then the headline mode")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--beam", type=int, default=c.Settings().beam)
        p.set_defaults(run=run)
    p = sub.add_parser("test", help="score every mode on test, with frozen settings")
    p.add_argument("--again", action="store_true")
    p.set_defaults(run=c.run_test)
    sub.add_parser("sizes", help="40, 120 or 361 points in the lexicon").set_defaults(run=c.run_sizes)
    sub.add_parser("misread", help="names said the way an English reader might").set_defaults(run=c.run_misread)


def add_use(sub) -> None:
    from p11_asr import demo
    p = sub.add_parser("demo", help="one sentence, five decoders, with sound")
    p.add_argument("--sentence", default=demo.SENTENCE, help='points as [LR3|Tai Chong] or [LR3|code]')
    p.add_argument("--voice", default="af_sarah")
    p.add_argument("--boost", type=float, help="weight of the sounds-like boost")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--no-pause", action="store_true")
    p.set_defaults(run=demo.run)
    p = sub.add_parser("transcribe", help="your own recording, as a chart line")
    p.add_argument("file")
    p.add_argument("--mode", choices=MODES, default="sounds")
    p.add_argument("--boost", type=float)
    p.add_argument("--alpha", type=float)
    p.add_argument("--beta", type=float)
    p.add_argument("--beam", type=int)
    p.add_argument("--size", type=int, choices=c.TIERS)
    p.set_defaults(run=c.run_transcribe)
    p = sub.add_parser("owner", help="score your own recordings of the test sentences")
    p.add_argument("--owner-dir", help="a folder with 000.wav, 001.wav, ...")
    p.add_argument("--script", action="store_true", help="print the lines to read")
    p.set_defaults(run=c.run_owner)
    p = sub.add_parser("faults", help="seven mistakes and their symptoms")
    p.add_argument("--inject", nargs="*", choices=list(FAULTS))
    p.set_defaults(run=c.run_faults)
    p = sub.add_parser("models", help="the models trained here, on 1 hour of test-clean")
    p.add_argument("name", nargs="*")
    p.set_defaults(run=c.run_models)
    sub.add_parser("layers", help="which encoder layers the head uses").set_defaults(run=c.run_layers)
    p = sub.add_parser("latency", help="real-time factor of each stage. Needs a quiet computer")
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(run=c.run_latency)
    p = sub.add_parser("errors", help="real mistakes of the headline mode on test")
    p.add_argument("--show", type=int, default=6, help="clips per kind of mistake")
    p.set_defaults(run=c.run_errors)
    sub.add_parser("report", help="rebuild REPORT.md and the plots from saved results").set_defaults(run=c.run_report)
    p = sub.add_parser("deck-data", help="the numbers and clips behind the deck")
    p.set_defaults(run=c.run_deck_data)
    p = sub.add_parser("all", help="run and save every printout. Tuning and test run only by name")
    p.add_argument("--only", nargs="*", choices=[n for n, _ in ALL_RUNS + ONE_TIME_RUNS])
    p.set_defaults(run=run_all)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="p11_asr", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=1)
    sub = parser.add_subparsers(required=True)
    add_setup(sub)
    add_study(sub)
    add_use(sub)
    args = parser.parse_args(argv)
    cap_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
