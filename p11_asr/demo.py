"""The guided demo: one charting sentence, decoded several ways, with sound.

What it is: a synthetic voice reads the sentence. The recognizer listens once.
Then each decoder writes it down, and each point is marked right or wrong. After
that, an ordinary sentence shows what a boost that is too strong does.

Why it exists in a voice agent: the customer cares about three words in this
sentence, and general accuracy says nothing about them.
"""
from __future__ import annotations

from p11_asr import CACHE_DIR, store
from p11_asr.console import heading, play, save_wav
from p11_asr.decoders import Settings, decode
from p11_asr.lexicon import by_code, load
from p11_asr.points import compare, find
from p11_asr.posteriors import listen
from p11_asr.sentences import parse
from p11_asr.speak import accent_of, say, sentence_sounds

SENTENCE = "Needled [LR3|Tai Chong], [LR14|Qi Men] and [LI4|He Gu], and he slept well."
ORDINARY = "He said the men were cold, and he had a sick child at home."
RISKY = "Cold hands, so she wants [SI15|Jian Zhong Shu] and [SP9|Yin Ling Quan] tomorrow."
STEPS = (("greedy", "What the network heard, letter by letter."),
         ("beam", "Beam search keeps several readings alive. There is still no language model."),
         ("lm", "An English language model fixes ordinary words. It has never seen these names."),
         ("hotwords", "Hotwords from the library. It pays for each syllable on its own."),
         ("sounds", "Our boost for whole names, spelled the way an English network hears them."))
TOO_HIGH = 40.0


def _pause(wanted: bool) -> None:
    if wanted:
        input("  [Enter] ")


def _record(line: str, voice: str):
    audio = say(sentence_sounds(parse(line).marked, accent_of(voice)), voice)
    return save_wav(CACHE_DIR / "examples" / f"demo_{len(line)}_{voice}.wav", audio), listen(audio)


def marks_line(sentence, text: str) -> str:
    _, marks = compare(list(sentence.said), text)
    return "   ".join(f"{by_code()[c].name} {'RIGHT' if m else 'WRONG'}" for c, m in zip(sentence.codes, marks))


def _with_code(found) -> str:
    """Tai Chong (LR3). A name that two points share gets both codes, for the practitioner to pick."""
    points = [p for p in load() if found.key in (p.code, p.key)]
    return f"{points[0].name} ({' or '.join(p.code for p in points)})"


def chart_line(text: str) -> str:
    """The sentence with its codes, the way it goes in the chart."""
    words, out, at = text.lower().split(), [], 0
    for f in find(text.lower()):
        out += words[at:f.start] + [_with_code(f)]
        at = f.end
    return " ".join(out + words[at:])


def run(args) -> None:
    try:
        settings = Settings(**store.load("settings")["settings"])
    except FileNotFoundError:
        settings = Settings()
    if args.boost is not None:
        settings = settings.but(sounds_weight=args.boost)
    sentence, wait = parse(args.sentence), not args.no_pause
    heading("1. A practitioner dictates a chart note")
    print(f"  Said: {sentence.text}\n  This is a synthetic voice ({args.voice}). The names are the hard part.")
    path, scores = _record(args.sentence, args.voice)
    play(path, not args.no_play)
    _pause(wait)
    heading("2. The same sound, written down five ways")
    for mode, why in STEPS:
        text = decode(scores, mode, settings)
        print(f"\n  {mode}: {why}\n    {text.lower()}\n    {marks_line(sentence, text)}")
        _pause(wait)
    heading("3. What a boost costs")
    path, plain = _record(ORDINARY, args.voice)
    print(f"  Said: {ORDINARY}")
    play(path, not args.no_play)
    print(f"    sounds, weight {TOO_HIGH:g}:  {decode(plain, 'sounds', settings.but(sounds_weight=TOO_HIGH)).lower()}")
    print("  Compare that with what was said. Then a sentence with two points in it:")
    path, hard = _record(RISKY, args.voice)
    print(f"\n  Said: {parse(RISKY).text}")
    play(path, not args.no_play)
    for weight in sorted({settings.sounds_weight, TOO_HIGH}):
        text = decode(hard, "sounds", settings.but(sounds_weight=weight))
        print(f"    sounds, weight {weight:g}:  {text.lower()}\n      {marks_line(parse(RISKY), text)}")
    print("  A wrong point looks just as tidy as a right one. That is why the study counts them.")
    _pause(wait)
    heading("4. The chart line")
    print("  " + chart_line(decode(scores, "sounds", settings)))
    _scoreboard()


def _scoreboard() -> None:
    heading("5. On the frozen test set")
    try:
        t = store.load("test")
    except FileNotFoundError:
        print("  Not scored yet.")
        return
    for mode in dict.fromkeys(("greedy", "lm", "hotwords", t["headline"])):
        names, wer = t["charting"][mode]["names"], t["speech"][mode]["wer"]
        print(f"  {mode:<11} names right {100 * names['rate']:5.1f}%   test-clean WER {100 * wer:5.2f}%")
    print("  Names: 150 invented sentences, synthetic voices. WER: people reading audiobooks.")
