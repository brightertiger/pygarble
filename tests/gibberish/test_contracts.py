"""Contracts every registered strategy must satisfy."""

import inspect
import re

import pytest

from pygarble import GarbleDetector, Strategy
from pygarble.gibberish.registry import EXTRAS
from pygarble.preprocessing import ascii_alpha_words
from pygarble.strategies import rare_trigram


def test_ascii_alpha_words_matches_legacy_regex():
    text = "Hello, wörld! it's 42 x-ray"
    assert ascii_alpha_words(text) == [
        "hello",
        "w",
        "rld",
        "it",
        "s",
        "x",
        "ray",
    ]


def test_rare_trigram_source_lists_each_entry_once():
    # IMPOSSIBLE_TRIGRAMS is a set literal, so duplicates collapse at
    # runtime; guard the source text instead.
    source = inspect.getsource(rare_trigram)
    entries = re.findall(r'"([a-z]{3})"', source)
    dupes = {e for e in entries if entries.count(e) > 1}
    assert not dupes


# Optional-extra strategies have their own tests (test_neural.py).
ALL = [s for s in Strategy if s not in EXTRAS]


@pytest.mark.parametrize("strategy", ALL, ids=lambda s: s.value)
@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\t", "a", "👍👏🙏", "你好世界", "Привет мир", "x" * 20000],
    ids=["empty", "spaces", "ws", "one", "emoji", "cjk", "cyrillic", "long"],
)
def test_every_strategy_survives_edge_inputs(strategy, text):
    detector = GarbleDetector(strategy)
    score = detector.score(text)
    assert 0.0 <= score <= 1.0
    assert detector.predict(text) is (score >= 0.5)
    analysis = detector.analyze(text)
    assert analysis.score == score
    if not text.strip():
        assert analysis.status == "insufficient_evidence"


@pytest.mark.parametrize("strategy", ALL, ids=lambda s: s.value)
def test_every_strategy_rejects_non_strings(strategy):
    detector = GarbleDetector(strategy)
    for bad in [None, 0, b"x", [1]]:
        with pytest.raises(TypeError):
            detector.predict(bad)


@pytest.mark.parametrize("strategy", ALL, ids=lambda s: s.value)
def test_every_strategy_is_listed_in_options(strategy):
    from pygarble.options import PARAMETERS
    from pygarble.registry import STRATEGY_MAP

    assert STRATEGY_MAP[strategy].__name__ in PARAMETERS


@pytest.mark.parametrize("strategy", ALL, ids=lambda s: s.value)
def test_instances_do_not_share_state(strategy):
    a = GarbleDetector(strategy, allowlist=["qxzjkwpv"])
    b = GarbleDetector(strategy)
    assert a.allowlist != b.allowlist
    assert a._strategy_instance is not b._strategy_instance


class TestNoDependencies:
    """Test that core strategies work without optional dependencies."""

    def test_markov_chain_no_deps(self):
        # Should work without any external dependencies
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        assert detector.predict("hello") is False

    def test_ngram_frequency_no_deps(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        assert detector.predict("hello") is False

    def test_word_lookup_no_deps(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        assert detector.predict("hello") is False

    def test_keyboard_pattern_no_deps(self):
        detector = GarbleDetector(Strategy.KEYBOARD_PATTERN)
        # KEYBOARD_PATTERN detects keyboard row sequences
        # It correctly identifies keyboard mashing
        assert detector.predict("asdfghjkl") is True

    def test_entropy_based_no_deps(self):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        assert detector.predict("hello") is False

    def test_vowel_ratio_no_deps(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("hello") is False


class TestNewStrategiesNoDeps:
    """Test that v0.4.0 strategies work without external dependencies."""

    def test_mojibake_no_deps(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        assert detector.predict("hello world") is False

    def test_pronounceability_no_deps(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        assert detector.predict("hello world") is False

    def test_unicode_script_no_deps(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        assert detector.predict("hello world") is False


class TestCoreContract:
    def test_batch_type_error_is_consistent(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threads=4)
        with pytest.raises(TypeError):
            detector.predict(["hello", 123, "world"])
        big = ["hello"] * 12
        big[5] = None
        with pytest.raises(TypeError):
            detector.predict(big)

    def test_none_single_input_raises(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        with pytest.raises(TypeError):
            detector.predict(None)

    def test_threshold_zero_empty_string_not_garbled(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threshold=0.0)
        assert detector.predict("") is False
        assert detector.predict("   ") is False

    def test_long_url_not_auto_flagged(self):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        url = "https://example.com/download/" + "a" * 1000
        assert detector.predict_proba(url) < 1.0
