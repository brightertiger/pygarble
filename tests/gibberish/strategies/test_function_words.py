"""Function-word density and collocation: casing and short words."""

import pytest

from pygarble import GarbleDetector, Strategy
from pygarble.data import FUNCTION_WORDS
from pygarble.preprocessing import title_case_ratio
from pygarble.strategies.function_word_density import (
    FunctionWordDensityStrategy,
)

ALL_CAPS_MASH = (
    "XKRF PLMQ BVZT NWSD JGHC TRBN MKPL QWRT ZXCV POIU "
    "LKJH MNBV GHJK TYUI VBNM RTYU DFGH CVBN ERTY XCVB"
)  # 20 tokens: zero-collocation text needs 20+ words to cross 0.5
PLAIN_13 = (
    "researchers analyzed thousands of samples collected across multiple "
    "regions during several recent years"
)


def test_function_word_table_is_shared():
    assert "the" in FUNCTION_WORDS
    assert "a" in FUNCTION_WORDS and "i" in FUNCTION_WORDS


def test_title_case_ratio_excludes_all_caps():
    assert title_case_ratio("Alice Bob Carol") == 1.0
    assert title_case_ratio("XKRF PLMQ") == 0.0
    assert title_case_ratio("I am") == pytest.approx(0.5)


def test_single_letter_function_words_count():
    detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
    assert detector._strategy_instance._tokenize("I am a cat") == [
        "i",
        "am",
        "a",
        "cat",
    ]


def test_all_caps_mash_is_not_title_case_exempt():
    fwd = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
    collocation = GarbleDetector(Strategy.WORD_COLLOCATION)
    assert fwd.score(ALL_CAPS_MASH) >= 0.5
    assert collocation.score(ALL_CAPS_MASH) >= 0.5


def test_plain_sentence_without_listed_collocations_is_clean():
    assert GarbleDetector(Strategy.WORD_COLLOCATION).score(PLAIN_13) < 0.5


def test_curly_apostrophe_keeps_contractions_whole():
    strategy = GarbleDetector(Strategy.WORD_COLLOCATION)._strategy_instance
    assert strategy._tokenize("don’t stop") == ["don't", "stop"]


class TestFunctionWordDensityStrategy:
    """Tests for function word density detection."""

    def test_valid_english_text(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        assert detector.predict("The cat sat on the mat") is False
        assert detector.predict("I have been to the store") is False
        assert (
            detector.predict("She was reading a book in the library") is False
        )

    def test_garbled_text(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        assert (
            detector.predict(
                "xkrf plmq bvzt nwsd jghc trbn mkpl wqzd lpnr fvxt"
            )
            is True
        )

    def test_short_text_exempt(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        # Fewer than 5 words -> exempt
        assert detector.predict("hello world") is False
        assert detector.predict("xkrf plmq bvzt") is False

    def test_all_caps(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        assert detector.predict("THE CAT SAT ON THE MAT AND THE DOG") is False

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        for text in ["The cat sat on the mat", "xkrf plmq bvzt nwsd jghc"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_valid_text_low_probability(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        proba = detector.predict_proba(
            "The quick brown fox jumps over the lazy dog"
        )
        assert proba < 0.5

    def test_garbled_high_probability(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        proba = detector.predict_proba(
            "xkrf plmq bvzt nwsd jghc trbn mkpl wqzd lpnr fvxt"
        )
        assert proba > 0.5

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_technical_short_text(self):
        """Short technical text should not be flagged."""
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        assert detector.predict("HTTP API REST") is False

    def test_text_with_some_function_words(self):
        """Text with even a few function words should pass."""
        detector = GarbleDetector(Strategy.FUNCTION_WORD_DENSITY)
        proba = detector.predict_proba(
            "Python is a great programming language for data science"
        )
        assert proba < 0.5


class TestFunctionWordDensityFix:
    """Real prose with few function words must not be flagged."""

    ML_SENTENCE = (
        "Machine learning models process natural language text using "
        "neural networks trained on massive datasets today"
    )

    def test_dense_technical_sentence_not_flagged(self):
        strategy = FunctionWordDensityStrategy()
        assert strategy.predict_proba(self.ML_SENTENCE) < 0.5
        assert strategy.predict(self.ML_SENTENCE) is False

    def test_gibberish_20_tokens_flagged(self):
        strategy = FunctionWordDensityStrategy()
        gibberish = (
            "rekxqz vbnmpo zxqwer plmokn qazwsx edcrfv tgbyhn ujmikl "
            "wsxedc rfvtgb yhnujm iklopz qwaszx erdfcv tyghbn uijklm "
            "opzxcw asdfgh zxcvbn qwerty"
        )
        assert strategy.predict_proba(gibberish) >= 0.5

    def test_scores_above_half_require_zero_function_words(self):
        strategy = FunctionWordDensityStrategy()
        # 15 words, exactly one function word -> must stay below 0.5
        text = "the " + " ".join(["gorilla"] * 14)
        assert strategy.predict_proba(text) < 0.5

    def test_abstains_below_min_words(self):
        strategy = FunctionWordDensityStrategy()
        assert strategy.applicable("HTTP API REST") is False
        assert strategy.applicable("one two three four five six") is True
