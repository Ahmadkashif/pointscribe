"""Sounds-like spellings: "jong foo" is how an English recognizer writes Zhong Fu.

What it is: the network was trained on English audiobooks. It hears "Feng Long"
well and writes "fung long". A hotword can only reward letters that the network
already considered, so boosting the pinyin spelling misses most names.

Here, each pinyin start and end gets a few English spellings, by rule. A name
gets every combination, with or without spaces. The phrase boost pays for any of
them, and the name is written in its proper spelling afterwards.

A spelling that is already ordinary English is dropped. "By way" sounds like Bai
Hui, but the big language model has seen "by way" thousands of times, so it stays
"by way". If two names share a spelling, the more common point wins. That can be
the wrong one, and the study counts how often.

The rules were written from the sound of each syllable and from dev clips only.

Why it exists in a voice agent: most speech products have a "sounds like" field
next to their custom words. This is why.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from itertools import product

from p11_asr import BIG_LM
from p11_asr.lexicon import load
from p11_asr.speak import BUZZED, STARTS

# [S14] pinyin -> how an English speller might write that sound
STARTS_HEARD = {"zh": ("j",), "q": ("ch",), "x": ("sh",), "c": ("ts",), "j": ("j", "g")}
ENDS_HEARD = {
    "a": ("a", "ah"), "ai": ("ai", "ie", "igh", "y"), "an": ("an", "on", "un"), "ang": ("ang", "ong", "ung"),
    "ao": ("ao", "ow", "au"), "e": ("e", "er", "u", "uh"), "ei": ("ei", "ay", "a"), "en": ("en", "un", "an"),
    "eng": ("eng", "ung"), "er": ("er", "ur"), "i": ("i", "ee", "ie"), "ia": ("ia", "ya", "a"),
    "ian": ("ian", "ien", "yen", "en"), "iang": ("iang", "yang", "yong", "ong"), "iao": ("iao", "iau", "yow", "ow"),
    "ie": ("ie", "ye", "e"), "in": ("in", "en", "ean"), "ing": ("ing", "eng"), "iong": ("iong", "ong"),
    "iu": ("iu", "io", "eo"), "o": ("o", "wo"), "ong": ("ong", "on", "ung"), "ou": ("ou", "o", "oe"),
    "u": ("u", "oo", "o", "oe"), "ua": ("ua", "wa"), "uai": ("uai", "why"), "uan": ("uan", "wan", "won"),
    "uang": ("uang", "wang", "wong"), "ue": ("ue", "we", "weh"), "ui": ("ui", "way", "uay"),
    "un": ("un", "wun"), "uo": ("uo", "wo", "wa")}
WHOLE_HEARD = {"yi": ("yi", "yee", "ye"), "yin": ("yin", "yen", "in"), "ying": ("ying", "ing"),
               "yu": ("yu", "you", "u"), "yuan": ("yuan", "u an", "you an", "uan"), "yue": ("yue", "yuay"),
               "yan": ("yan", "yen"), "wu": ("wu", "woo")}
BUZZED_HEARD = ("i", "er", "ur", "ir")

# The rules were frozen before any test clip was rendered. A test fails if one spelling changes.
RULES_SHA256 = "aea6afc4a5af2e2fb4e7300671d874fac13cac0f2c5ebea39a312e1005e348d0"


def rules_hash() -> str:
    """Hash of the rules, and of the whole spelling table that they make."""
    everything = [STARTS_HEARD, ENDS_HEARD, WHOLE_HEARD, BUZZED_HEARD, heard_as()]
    return hashlib.sha256(json.dumps(everything, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=None)
def spellings(syllable: str) -> tuple[str, ...]:
    """The pinyin first, then what it sounds like."""
    if syllable in WHOLE_HEARD:
        return WHOLE_HEARD[syllable]
    start = next((s for s in STARTS if syllable.startswith(s)), "")
    end = syllable[len(start):]
    ends = BUZZED_HEARD if start in BUZZED and end == "i" else ENDS_HEARD[end]
    heard = [a + b for a in STARTS_HEARD.get(start, (start,)) for b in ends]
    return tuple(dict.fromkeys([syllable, *heard]))


@lru_cache(maxsize=1)
def _ordinary() -> tuple[set, set]:
    """Single words and word pairs that the big English model has seen."""
    from p11_asr.lexicon_lm import read_arpa
    words, pairs = set(), set()
    for order, _, gram, _ in read_arpa(BIG_LM):
        if order == 3:
            break
        (words if order == 1 else pairs).add(gram[0] if order == 1 else gram)
    return words, pairs


def is_ordinary(phrase: str) -> bool:
    """True if every neighbouring pair is seen English, or if it's one known word."""
    words, pairs = _ordinary()
    parts = phrase.split()
    return parts[0] in words if len(parts) == 1 else all(p in pairs for p in zip(parts, parts[1:]))


@lru_cache(maxsize=None)
def heard_as(size: int = 361) -> dict[str, str]:
    """Every accepted spelling, in capitals -> the proper name, in capitals."""
    table: dict[str, str] = {}
    points = sorted(load(size), key=lambda p: p.tier)
    for p in points:                                    # proper spellings always win
        table[p.name.upper()] = table[p.key.upper()] = p.name.upper()
    for p in points:
        for parts in product(*(spellings(s) for s in p.words.split())):
            for phrase in {" ".join(parts).upper(), "".join(parts).upper().replace(" ", "")}:
                if phrase not in table and not is_ordinary(phrase):
                    table[phrase] = p.name.upper()
    return table


def write_names(text: str, table: dict[str, str]) -> str:
    """Replace each sounds-like spelling with the proper name, longest first."""
    words, out, i = text.split(), [], 0
    longest = 1 + max(k.count(" ") for k in table)
    while i < len(words):
        n = next((n for n in range(longest, 0, -1) if " ".join(words[i:i + n]) in table), 0)
        out.append(table[" ".join(words[i:i + n])] if n else words[i])
        i += n or 1
    return " ".join(out)


# [S18] do the voices say what the rules expect?
def rule_match(name: str, style: str, accent: str = "en-us") -> bool:
    """True if an English voice reading one of the sounds-like spellings says exactly what the TTS clip says.

    The pinyin spelling is left out: the misread style reads that one, so it would always match.
    Stress marks are ignored.
    """
    from p11_asr.speak import english_sounds, name_sounds

    def bare(sounds: str) -> str:
        return "".join(c for c in sounds if c not in "\u02c8\u02cc ")
    spoken = bare(name_sounds(name) if style == "trained" else english_sounds(name, accent))
    proper = {name.upper(), name.upper().replace(" ", "")}
    return any(bare(english_sounds(k.lower(), accent)) == spoken
               for k, v in heard_as().items() if v == name.upper() and k not in proper)
