"""Say charting sentences with a synthetic voice, so that there is something to score.

What it is: Kokoro-82M turns phonemes into audio. The ordinary words come from
espeak-ng, which is already installed as a library. Point names can't: espeak
reads "Qi Men" as "kai men". Here, each pinyin syllable is a start and an end,
each with an English sound, the way an English-speaking practitioner might say
it: "tie chong", "chee mun". Tones are not said.

`style="misread"` keeps espeak's own guesses, as a stress test.

All audio made here is TTS and is labelled TTS wherever it is used. It is
cleaner than a real treatment room.

Why it exists in a voice agent: a synthetic test set can be built in an hour,
and it finds the big problems before anyone is asked to record.
"""
from __future__ import annotations

import ctypes
import json
import re
from functools import lru_cache

import numpy as np

from p11_asr import CACHE_DIR, SAMPLE_RATE_HZ
from p11_asr.fetch import DEV_VOICES, TEST_VOICES, VOICE_DIR
from p11_asr.lexicon import code_words
from p11_asr.sentences import Sentence, load

KOKORO_RATE_HZ = 24_000
STYLE_SIZE = 256
PAD_S = 0.25
STYLES = ("trained", "misread")

# [S18] pinyin, said by an English speaker
STARTS = {"zh": "ʤ", "ch": "ʧ", "sh": "ʃ", "b": "b", "p": "p", "m": "m", "f": "f", "d": "d", "t": "t", "n": "n",
          "l": "l", "g": "ɡ", "k": "k", "h": "h", "j": "ʤ", "q": "ʧ", "x": "ʃ", "r": "ɹ", "z": "dz", "c": "ts",
          "s": "s", "y": "j", "w": "w"}
ENDS = {"a": "ˈɑ", "ai": "ˈI", "an": "ˈɑn", "ang": "ˈɑŋ", "ao": "ˈW", "e": "ˈʌ", "ei": "ˈA", "en": "ˈʌn",
        "eng": "ˈʌŋ", "er": "ˈɜɹ", "i": "ˈi", "ia": "jˈɑ", "ian": "jˈɛn", "iang": "jˈɑŋ", "iao": "jˈW", "ie": "jˈɛ",
        "in": "ˈin", "ing": "ˈiŋ", "iong": "jˈɔŋ", "iu": "jˈO", "o": "wˈɔ", "ong": "ˈɔŋ", "ou": "ˈO", "u": "ˈu",
        "ua": "wˈɑ", "uai": "wˈI", "uan": "wˈɑn", "uang": "wˈɑŋ", "ue": "wˈɛ", "ui": "wˈA", "un": "wˈʌn",
        "uo": "wˈɔ"}
WHOLE = {"yi": "jˈi", "yin": "jˈin", "ying": "jˈiŋ", "yu": "jˈu", "yuan": "juˈɛn", "yue": "juˈɛ", "yan": "jˈɛn",
         "wu": "wˈu", "wo": "wˈɔ"}
BUZZED = {"zh", "ch", "sh", "r", "z", "c", "s"}          # after these, "i" sounds like "er"

# espeak writes IPA. Kokoro was trained with single letters for these sounds.
ESPEAK_TO_KOKORO = (("aɪ", "I"), ("aʊ", "W"), ("dʒ", "ʤ"), ("eɪ", "A"), ("tʃ", "ʧ"), ("ɔɪ", "Y"), ("oʊ", "O"),
                    ("əʊ", "Q"), ("ɚ", "əɹ"), ("ɝ", "ɜɹ"), ("ɐ", "ə"), ("ː", ""), ("ɾ", "T"), ("r", "ɹ"))


def syllable_sounds(syllable: str) -> str:
    if syllable in WHOLE:
        return WHOLE[syllable]
    start = next((s for s in STARTS if syllable.startswith(s)), "")
    end = syllable[len(start):]
    if start in BUZZED and end == "i":
        return STARTS[start] + "ˈɜɹ"
    return STARTS.get(start, "") + ENDS[end]


def name_sounds(name: str) -> str:
    return " ".join(syllable_sounds(s) for s in name.lower().split())


@lru_cache(maxsize=1)
def _espeak():
    import espeakng_loader
    library = ctypes.CDLL(espeakng_loader.get_library_path())
    if library.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode(), 0) <= 0:
        raise RuntimeError("espeak-ng did not start")
    library.espeak_TextToPhonemes.restype = ctypes.c_char_p
    return library


def english_sounds(text: str, accent: str = "en-us") -> str:
    """Ordinary words to Kokoro phonemes."""
    library = _espeak()
    library.espeak_SetVoiceByName(accent.encode())
    pointer, out = ctypes.c_char_p(text.encode()), []
    while pointer.value:
        out.append(library.espeak_TextToPhonemes(ctypes.byref(pointer), 1, 2).decode())
    sounds = " ".join(out)
    for old, new in ESPEAK_TO_KOKORO:
        sounds = sounds.replace(old, new)
    return sounds


def sentence_sounds(marked: str, accent: str = "en-us", style: str = "trained") -> str:
    """'needled [LR3|Tai Chong], then rest' -> phonemes, keeping commas as pauses."""
    out = []
    for piece in re.split(r"(\[[^\]]+\]|,)", marked):
        if piece == ",":
            out[-1] += ","
        elif piece.startswith("["):
            code, form = piece[1:-1].split("|")
            if form == "code":
                out.append(english_sounds(code_words(code), accent))
            else:
                out.append(name_sounds(form) if style == "trained" else english_sounds(form, accent))
        elif piece.strip():
            out.append(english_sounds(piece.strip(), accent))
    return " ".join(out) + "."


@lru_cache(maxsize=1)
def _engine():
    from p05_seqprob.voice import _engine as p5_engine
    return p5_engine()                      # the Kokoro model that P5 downloaded, read-only


def say(sounds: str, voice: str, speed: float = 1.0) -> np.ndarray:
    """Phonemes to 16 kHz audio, with a short silence on both sides."""
    from scipy.signal import resample_poly
    session, vocab = _engine()
    unknown = {c for c in sounds if c not in vocab}
    if unknown:
        raise ValueError(f"Kokoro has no symbol for {sorted(unknown)}")
    path = VOICE_DIR / f"{voice}.bin"
    if not path.exists():
        raise FileNotFoundError(f"voice {voice}. Run: ./vl -m p11_asr fetch --only voices")
    ids = [0, *(vocab[c] for c in sounds), 0]
    styles = np.fromfile(path, dtype=np.float32).reshape(-1, 1, STYLE_SIZE)
    audio = session.run(None, {"input_ids": np.array([ids], dtype=np.int64), "style": styles[len(ids) - 2],
                               "speed": np.array([speed], dtype=np.float32)})[0].ravel()
    audio = resample_poly(audio, 2, 3).astype(np.float32)
    silence = np.zeros(int(PAD_S * SAMPLE_RATE_HZ), dtype=np.float32)
    return np.clip(np.concatenate([silence, audio, silence]), -1, 1)


def accent_of(voice: str) -> str:
    return "en-gb" if voice.startswith("b") else "en-us"


def voices_for(sentence: Sentence, split: str) -> tuple[str, str]:
    """Two different voices per sentence, dealt in turn."""
    voices = DEV_VOICES if split == "dev" else TEST_VOICES
    first = sentence.number % len(voices)
    step = 1 + (sentence.number // len(voices)) % (len(voices) - 1)
    return voices[first], voices[(first + step) % len(voices)]


def clip_path(split: str, sentence: Sentence, voice: str, style: str = "trained"):
    return CACHE_DIR / "charting" / f"{split}_{style}" / f"{sentence.number:03d}_{voice}.wav"


def render(split: str, style: str = "trained", speed: float = 1.0) -> list:
    """Make every clip of a set that isn't there yet. Returns (sentence, voice, path)."""
    import soundfile as sf
    clips = []
    for s in load(split):
        for voice in voices_for(s, split):
            path = clip_path(split, s, voice, style)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".part.wav")
                sf.write(part, say(sentence_sounds(s.marked, accent_of(voice), style), voice, speed), SAMPLE_RATE_HZ)
                part.rename(path)
            clips.append((s, voice, path))
    return clips
