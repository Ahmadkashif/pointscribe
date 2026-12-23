"""Command line for P11 Real ASR (Pointscribe).

    ./vl -m p11_asr prepare --scores dev      run the recognizer once per clip
    ./vl -m p11_asr tune-lm                   choose alpha and beta on dev
    ./vl -m p11_asr tune-boost                choose the weights and the headline mode on dev
    ./vl -m p11_asr test                      score the test set, once
    ./vl -m p11_asr <subcommand> -h

Every knob is a flag here.
"""
from __future__ import annotations

import argparse

from p11_asr import cap_threads, commands as c
from p11_asr.features import ENCODERS
from p11_asr.prepare import SCORE_SETS

FEATURE_SETS = ("train-1h", "train-10h", "dev", "test-1h")


def add_setup(sub) -> None:
    p = sub.add_parser("lexicon", help="the 361 points")
    p.add_argument("--size", type=int, choices=c.TIERS, default=361)
    p.add_argument("--show", type=int, default=10)
    p.set_defaults(run=c.run_lexicon)
    p = sub.add_parser("sounds", help="the sounds-like spellings of a name")
    p.add_argument("name", nargs="*", default=["Zhong Fu", "Feng Long", "Bai Hui"])
    p.add_argument("--size", type=int, choices=c.TIERS, default=361)
    p.set_defaults(run=c.run_sounds)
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="p11_asr", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=1)
    sub = parser.add_subparsers(required=True)
    add_setup(sub)
    add_study(sub)
    args = parser.parse_args(argv)
    cap_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
