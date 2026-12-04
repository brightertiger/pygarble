"""PatternMatching: real words and round numbers are not patterns."""

import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy


@pytest.mark.parametrize(
    "text",
    [
        "The strengths of the plan are clear",
        "It was worthwhile after all",
        "A nightclub and a birthplace",
        "We raised 10000 dollars for the school",
    ],
)
def test_english_with_consonant_runs_or_round_numbers_is_clean(text):
    assert GarbleDetector(Strategy.PATTERN_MATCHING).score(text) < 0.5
    assert EnsembleDetector(profile="english_extended").predict(text) is False


@pytest.mark.parametrize("text", ["asdfghjkl", "AAAAAAA", "xkrfplmqbvzt"])
def test_true_patterns_still_fire(text):
    assert GarbleDetector(Strategy.PATTERN_MATCHING).predict(text) is True


def test_custom_consonant_cluster_override_is_honoured():
    detector = GarbleDetector(
        Strategy.PATTERN_MATCHING,
        patterns={"consonant_cluster": r"[bcdfghjklmnpqrstvwxz]{3,}"},
    )
    # "xkr" is a novel word with a 3-consonant run under the custom rule
    assert detector.predict("xkr") is True
    # dictionary words are never fed to consonant_cluster
    assert detector.predict("strengths") is False


def test_alternating_pattern_is_letters_only():
    detector = GarbleDetector(Strategy.PATTERN_MATCHING)
    assert detector.score("abababab") >= 0.5
    assert detector.score("0000000123") < 0.5


def test_custom_patterns_with_override_defaults():
    detector = GarbleDetector(
        Strategy.PATTERN_MATCHING,
        patterns={"custom": r"\d{3}-\d{4}"},
        override_defaults=True,
    )
    assert detector.score("123-4567") >= 0.5
    assert detector.score("hello") == 0.0


class TestPatternMatchingCompilation:
    def test_pattern_compilation_happens_once(self):
        detector = GarbleDetector(Strategy.PATTERN_MATCHING)
        compiled = detector._strategy_instance._compiled_patterns
        assert all(hasattr(p, "search") for p in compiled.values())

    def test_custom_patterns_compiled(self):
        detector = GarbleDetector(
            Strategy.PATTERN_MATCHING, patterns={"custom": r"\d{3}-\d{4}"}
        )
        compiled = detector._strategy_instance._compiled_patterns
        assert "custom" in compiled
        assert compiled["custom"].search("123-4567") is not None


class TestPatternMatchingFix:
    """A single strong pattern match must be decisive (proba >= 0.6)."""

    def test_single_pattern_match_fires(self):
        detector = GarbleDetector(Strategy.PATTERN_MATCHING)
        assert detector.predict_proba("asdfghjkl") >= 0.5
        assert detector.predict("asdfghjkl") is True

    def test_normal_text_matches_nothing(self):
        detector = GarbleDetector(Strategy.PATTERN_MATCHING)
        assert detector.predict_proba("hello world") == 0.0
        assert detector.predict("hello world") is False

    def test_more_matches_score_higher(self):
        detector = GarbleDetector(Strategy.PATTERN_MATCHING)
        one_ish = detector.predict_proba("AAAAAAA")
        many = detector.predict_proba("AAAAAAA qwerty !!!### 123456789")
        assert many > one_ish >= 0.6


def test_pattern_matching_options_raise_value_error():
    # F6: every invalid option is a ValueError naming the problem.
    with pytest.raises(ValueError, match=r"unterminated|missing \)"):
        GarbleDetector("pattern_matching", patterns={"x": "("})
    with pytest.raises(ValueError, match="override_defaults"):
        GarbleDetector("pattern_matching", override_defaults="yes")


def test_laughter_and_held_letters_are_not_garbled():
    detector = EnsembleDetector(profile="english_extended")
    for text in ["hahaha that is so funny", "mmhmm ok", "sooooo good"]:
        assert detector.predict(text) is False, text
    for text in ["ababababababab", "asdfasdfasdfasdf", "xxxxxxxxxxxxxxxx"]:
        assert detector.predict(text) is True, text
