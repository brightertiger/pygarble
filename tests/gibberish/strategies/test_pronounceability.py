"""Pronounceability: real onsets are valid; min_word_length is honoured."""

import time

import pytest

from pygarble import GarbleDetector, Strategy
from pygarble.gibberish.strategies.pronounceability import (
    PronounceabilityStrategy,
)


@pytest.mark.parametrize(
    "word",
    [
        "squonk",
        "squib",
        "sphinxes",
        "chlorinate",
        "schlep",
        "ghoulish",
        "sclerotic",
        "phlox",
    ],
)
def test_valid_english_onsets_are_not_violations(word):
    assert GarbleDetector(Strategy.PRONOUNCEABILITY).score(word) < 0.5


def test_min_word_length_is_honoured():
    strict = GarbleDetector(Strategy.PRONOUNCEABILITY, min_word_length=2)
    lenient = GarbleDetector(Strategy.PRONOUNCEABILITY)
    assert strict.score("xkq bkx") > 0.0
    assert lenient.score("xkq bkx") == 0.0


def test_gibberish_still_fires():
    assert GarbleDetector(Strategy.PRONOUNCEABILITY).predict("bkxq tpfk vzjk")


def test_dead_helper_removed():
    from pygarble.strategies.pronounceability import PronouncabilityStrategy

    assert not hasattr(PronouncabilityStrategy, "_extract_consonant_clusters")


class TestPronouncabilityStrategy:
    """Tests for phonotactic-based pronounceability detection."""

    def test_valid_english_text(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        assert detector.predict("hello world") is False
        assert detector.predict("the quick brown fox") is False
        assert detector.predict("string theory") is False

    def test_unpronounceable_clusters(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        # Text with forbidden consonant clusters
        assert detector.predict("xkcd qwfp zxcv bkpt") is True

    def test_no_vowels(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        # All consonants - unpronounceable
        assert detector.predict("bcdfghjklmnp qrstvwxyz") is True

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        for text in ["hello", "xkcd", "the cat sat"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_short_text(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        # Very short text returns 0.0
        assert detector.predict_proba("hi") == 0.0

    def test_numbers_only(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        # No letters to analyze
        assert detector.predict("12345") is False

    def test_valid_consonant_clusters(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        # Valid English clusters
        assert detector.predict("strong stream") is False
        assert detector.predict("through the threshold") is False

    def test_custom_threshold(self):
        detector = GarbleDetector(
            Strategy.PRONOUNCEABILITY, forbidden_cluster_threshold=5
        )
        # "xkcd" has an impossible onset, so the onset check
        # correctly detects it regardless of forbidden_cluster_threshold
        proba = detector.predict_proba("xkcd test")
        assert proba > 0.5

        # Valid English text is not affected by threshold changes
        proba_valid = detector.predict_proba("hello world test")
        assert proba_valid < 0.5

    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            GarbleDetector(
                Strategy.PRONOUNCEABILITY, forbidden_cluster_threshold=0
            )
        with pytest.raises(ValueError):
            GarbleDetector(Strategy.PRONOUNCEABILITY, vowel_min_ratio=1.5)


class TestPronounceabilityRegressions:
    """'y' acts as a vowel in non-initial positions."""

    @pytest.mark.parametrize(
        "text",
        [
            "rhythm",
            "sync systems byte myth",
            "MY GYM RHYTHM MYTHS",
            "pneumonia pneumatic patients treated",
        ],
    )
    def test_y_words_and_valid_onsets_not_flagged(self, text):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        assert detector.predict_proba(text) < 0.5
        assert detector.predict(text) is False

    @pytest.mark.parametrize(
        "text",
        [
            "xkcd qwfp zxcv",
            "xkcd qwfp zxcv bkpt",
            "bcdfghjklmnp qrstvwxyz",
        ],
    )
    def test_gibberish_still_flagged(self, text):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        assert detector.predict_proba(text) >= 0.5


def test_pronounceability_is_linear_on_long_consonant_run_and_unchanged():
    # F1: scores pinned at full repr before the fix.
    detector = GarbleDetector("pronounceability")
    pinned = {
        "CSFXbon": "0.9849999999999999",
        "BDRßTNDmv": "0.99",
        "mnbvcxz": "0.99",
        "Rhythms and strengths in myths": "0.0",
        "asdkjh qwpoeiru zmxncbv": "1.0",
    }
    for text, score in pinned.items():
        assert repr(detector.predict_proba(text)) == score, text
    # Time only the coda routine: the rest of the pipeline is linear but
    # slow under coverage. The quadratic coda took about 10 s on this word.
    word = "xkcdqwrtzpl" * 100_000
    strategy = PronounceabilityStrategy()
    start = time.perf_counter()
    assert strategy._get_word_coda(word) == word
    assert time.perf_counter() - start < 3.0
