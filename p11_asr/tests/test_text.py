"""The scoring kit, the lexicon, the sentences and the spelling rules. No models needed."""
import ast
from pathlib import Path

import pytest

from p11_asr import sentences
from p11_asr.eval import Normalizer, basic, score
from p11_asr.lexicon import load, names, shared_names
from p11_asr.points import compare, false_alarms, find
from p11_asr.sounds import RULES_SHA256, rules_hash, spellings, write_names

HERE = Path(__file__).parents[1]


def test_scoring_kit_imports_nothing_from_the_project():
    for file in (HERE / "eval").glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else \
                [a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert all(not m.startswith("p11_asr") or m.startswith("p11_asr.eval") for m in modules), file


def test_wer_counts_each_kind_of_error():
    s = score(["a b c d"], ["a x c d e"])
    assert s.wer == pytest.approx(2 / 4)
    assert score(["a b"], ["a b"]).wer == 0


def test_wer_agrees_with_jiwer():
    jiwer = pytest.importorskip("jiwer")
    refs, hyps = ["the cat sat on the mat", "he has a cold"], ["the cat sit on mat", "she has a bad cold"]
    assert score(refs, hyps).wer == pytest.approx(jiwer.wer(refs, hyps))


def test_basic_normalizer_only_tidies():
    assert basic("Tai Chong, and LIVER four!") == "tai chong and liver four"
    assert Normalizer("basic")("A,  b") == "a b"


def test_lexicon_has_361_points_in_three_tiers():
    assert [len(load(n)) for n in (40, 120, 361)] == [40, 120, 361]
    assert len({p.code for p in load()}) == 361
    assert len(shared_names()) == 6 and len(set(names())) == 355


def test_test_sentences_are_the_frozen_ones():
    assert sentences.test_hash() == sentences.TEST_SHA256
    assert len(sentences.load("test")) == 150 and len(sentences.load("dev")) == 80


def _runs(split, field):
    return {r for s in sentences.load(split) for r in sentences.word_runs(getattr(s, field), 4)}


def test_no_four_word_run_is_shared_by_dev_and_test():
    """The frozen rule: point names are cut out first, because both sets must name points."""
    assert not _runs("dev", "marked") & _runs("test", "marked")


def test_the_overlap_with_names_left_in_is_the_known_one():
    """Two short runs are shared once the names are put back. Neither is a whole sentence."""
    assert _runs("dev", "text") & _runs("test", "text") == {
        ("nothing", "felt", "at", "tai"), ("san", "yin", "jiao", "and")}


def test_points_are_found_by_name_and_by_code():
    assert len(find(basic("needle tai chong and liver three"))) == 2
    assert not find("he said the men were cold")


def test_a_wrong_point_is_not_a_right_one():
    said = list(sentences.load("dev")[0].said)
    assert all(compare(said, sentences.load("dev")[0].text)[1])
    assert not any(compare(said, "nothing here")[1])
    assert false_alarms("he took the bus home", "he took tai chong home") == 1


def test_every_syllable_has_spellings_and_pinyin_comes_first():
    for p in load():
        for s in p.words.split():
            assert spellings(s)[0] == s


def test_spelling_is_replaced_by_the_proper_name():
    table = {"JONG FOO": "ZHONG FU", "FUNGLONG": "FENG LONG"}
    assert write_names("MOXA ON JONG FOO AND FUNGLONG", table) == "MOXA ON ZHONG FU AND FENG LONG"


def test_spelling_rules_are_the_frozen_ones():
    from p11_asr import BIG_LM
    if not BIG_LM.exists():
        pytest.skip("needs data/librispeech_lm, which decides which spellings are ordinary English")
    assert rules_hash() == RULES_SHA256


def test_every_subcommand_shows_its_help(capsys):
    from p11_asr.__main__ import ALL_RUNS, ONE_TIME_RUNS, main
    for name in {argv[0] for _, argv in ALL_RUNS + ONE_TIME_RUNS} | {"train", "prepare", "owner", "transcribe"}:
        with pytest.raises(SystemExit) as stop:
            main([name, "-h"])
        assert stop.value.code == 0
