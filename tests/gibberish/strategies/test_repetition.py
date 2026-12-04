"""Repetition: digits and short emphasis are not repetition evidence."""

import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy
from pygarble.strategies.repetition import RepetitionStrategy


@pytest.mark.parametrize(
    "text",
    [
        "One million is written 1000000",
        "very very very good",
        "Order 000000123 shipped",
    ],
)
def test_digit_runs_and_short_emphasis_are_clean(text):
    assert GarbleDetector(Strategy.REPETITION).score(text) < 0.5
    assert EnsembleDetector(profile="english_extended").predict(text) is False


@pytest.mark.parametrize(
    "text", ["aaaaaaaaaa", "abababababab", "test test test", "no no no no no"]
)
def test_documented_repetition_still_fires(text):
    assert GarbleDetector(Strategy.REPETITION).predict(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "One hundred million is 100000000",
        "Account 0000000000 closed",
        "Call 1212121212 now",
    ],
)
def test_repeated_digit_units_are_not_repetition(text):
    assert GarbleDetector(Strategy.REPETITION).score(text) < 0.5
    assert EnsembleDetector(profile="english_extended").predict(text) is False


@pytest.mark.parametrize("text", ["abababababab", "abcabcabcabc"])
def test_repeated_letter_units_still_fire(text):
    assert GarbleDetector(Strategy.REPETITION).score(text) >= 0.5


NORMAL_PARAGRAPH = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant mountains. Children play in the park as birds sing "
    "their evening songs. A gentle breeze carries the scent of blooming "
    "flowers across the quiet neighborhood streets tonight."
)


class TestRepetitionDiversityLengthAware:
    """Bug 1: unique chars cap at 36, so long normal paragraphs failed
    the diversity floor and were flagged."""

    def test_normal_paragraph_not_flagged(self):
        strategy = RepetitionStrategy()
        assert len(NORMAL_PARAGRAPH) > 150
        assert strategy.predict_proba(NORMAL_PARAGRAPH) < 0.3

    def test_long_normal_text_not_flagged(self):
        strategy = RepetitionStrategy()
        text = (NORMAL_PARAGRAPH + " ") * 2  # ~500 chars
        assert strategy.predict_proba(text) < 0.3

    def test_low_diversity_still_flagged(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("aaaaabbbbbaaaaabbbbb") >= 0.5


class TestRepetitionWhitespaceAndFormatting:
    """Bug 2: (.)\\1{3,} matched whitespace/punctuation runs."""

    def test_aligned_whitespace_not_flagged(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("name          value") < 0.3

    def test_section_divider_not_flagged(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("Section ----------") < 0.3

    def test_repeated_letters_still_flagged(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("aaaaaaa") >= 0.5


class TestRepetitionWordLevel:
    """Bug 3: docstring promised word-level detection that didn't exist."""

    def test_single_repeated_word(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("test test test") >= 0.5

    def test_repeated_word_four_times(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("buffalo buffalo buffalo buffalo") >= 0.5

    def test_two_word_cycle(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("foo bar foo bar foo bar") >= 0.5

    def test_occasional_repeats_not_flagged(self):
        strategy = RepetitionStrategy()
        assert strategy.predict_proba("it is what it is") < 0.5


def test_numbers_tables_and_structured_tokens_are_not_llm_loops():
    detector = EnsembleDetector(profile="llm_output")
    for text in [
        "Scores: 1, 1, 1, 2",
        "timecode 00:00:00:00 start",
        "MAC ff:ff:ff:ff:ff:ff",
        "| 0 | 0 | 0 | 0 |",
    ]:
        assert detector.predict(text) is False, text
    for text in [
        "the the the the the the the the",
        "abcabcabcabcabcabc",
        "The cat sat on the mat. " * 5,
        # Long digit loops are degenerate output again.
        "The answer is " + "1, " * 300,
        "0 " * 500,
        "42 " * 200,
        "0." * 200,
        "1" * 25,
        "12 " * 11,
    ]:
        assert detector.predict(text) is True, text
