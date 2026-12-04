"""VowelRatio: parameters are validated; tiny inputs abstain."""

import pytest

from pygarble import GarbleDetector, Strategy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_vowel_ratio": 5.0},
        {"max_vowel_ratio": -1},
        {"consonant_cluster_len": -3},
        {"min_vowel_ratio": 0.7, "max_vowel_ratio": 0.6},
        {"min_length": 0},
    ],
)
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        GarbleDetector(Strategy.VOWEL_RATIO, **kwargs)


@pytest.mark.parametrize("text", ["a", "I", "Hmm", "Shh", "Mr. Ng"])
def test_tiny_inputs_abstain(text):
    detector = GarbleDetector(Strategy.VOWEL_RATIO)
    assert detector.predict(text) is False
    assert detector.analyze(text).status == "insufficient_evidence"


def test_real_signals_still_fire():
    detector = GarbleDetector(Strategy.VOWEL_RATIO)
    assert detector.predict("bcdfghjklmnpqrstvwxyz") is True
    assert detector.predict("aeiouaeiou") is True
    assert detector.predict("hello world") is False


class TestVowelRatioStrategy:
    def test_vowel_ratio_normal_text(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("hello world") is False
        assert detector.predict("this is normal english text") is False

    def test_vowel_ratio_no_vowels(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("bcdfghjklmnpqrstvwxyz") is True
        assert detector.predict_proba("bcdfghjklmnpqrstvwxyz") > 0.5

    def test_vowel_ratio_all_vowels(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("aeiouaeiou") is True
        assert detector.predict_proba("aeiouaeiou") > 0.5

    def test_vowel_ratio_proba_range(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        proba = detector.predict_proba("hello world")
        assert 0.0 <= proba <= 1.0

    def test_vowel_ratio_custom_thresholds(self):
        detector = GarbleDetector(
            Strategy.VOWEL_RATIO, min_vowel_ratio=0.3, max_vowel_ratio=0.5
        )
        assert detector.predict("aeiouaeiou") is True

    def test_vowel_ratio_empty_string(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_vowel_ratio_numbers_only(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("123456789") is False
        assert detector.predict_proba("123456789") == 0.0


class TestVowelRatioFix:
    """'y' must act as a vowel in otherwise-vowelless words; long
    uppercase gibberish must not be exempted as an acronym; predict must
    agree with predict_proba."""

    @pytest.mark.parametrize(
        "text",
        ["my gym crypt", "sky fly try dry", "rhythm", "strengths", "sixths"],
    )
    def test_y_words_not_flagged(self, text):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict_proba(text) < 0.5
        assert detector.predict(text) is False

    def test_uppercase_gibberish_flagged(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict_proba("QWRTPZXCV KLMNBVCX") >= 0.5
        assert detector.predict("QWRTPZXCV KLMNBVCX") is True

    def test_short_acronyms_still_exempt(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict("the NHS and HTML docs") is False

    def test_lowercase_gibberish_still_flagged(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        assert detector.predict_proba("zxcvbnm qwrtp") >= 0.5
        assert detector.predict("zxcvbnm qwrtp") is True

    def test_predict_agrees_with_proba(self):
        detector = GarbleDetector(Strategy.VOWEL_RATIO)
        for text in ["sixths", "rhythm", "strengths", "zxcvbnm qwrtp"]:
            assert detector.predict(text) == (
                detector.predict_proba(text) >= 0.5
            )


def test_accented_and_non_latin_letters_are_not_consonants():
    detector = GarbleDetector(Strategy.VOWEL_RATIO)
    assert detector.predict_proba("déjà vu") == 0.0
    signal = detector.analyze("Привет мир").signals[0]
    assert (signal.score, signal.applicable) == (0.0, False)
    assert detector.predict("xkcdqwzt") is True
