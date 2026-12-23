"""A small, generic scoring kit for speech recognizers. Later projects import it.

    from p11_asr.eval import Normalizer, score, Timer

It takes lists of reference and output text. It knows nothing about this
project's models, data or point names, and a test checks that it imports
nothing else from p11_asr.
"""
from p11_asr.eval.dump import dump_errors, worst
from p11_asr.eval.normalize import Normalizer, basic
from p11_asr.eval.timer import Timer
from p11_asr.eval.wer import Score, align, interval, paired_change, score

__all__ = ["Normalizer", "Score", "Timer", "align", "basic", "dump_errors", "interval", "paired_change", "score",
           "worst"]
