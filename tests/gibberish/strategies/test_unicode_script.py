"""UnicodeScript: only confusable-script mixing inside a word is spoofing."""

import pytest

from pygarble import GarbleDetector, Strategy


@pytest.mark.parametrize(
    "text",
    [
        "私はiPhoneを使います",
        "我用Python写代码",
        "The α-helix is stable",
        "cells were 5 μm wide",
        "E=mc² with Δt",
        "Hello, World! 123",
    ],
)
def test_natural_script_mixing_is_clean(text):
    assert GarbleDetector(Strategy.UNICODE_SCRIPT).score(text) < 0.5


@pytest.mark.parametrize("text", ["pаypal", "gооgle login", "аpple"])
def test_confusable_mixing_inside_a_word_fires(text):
    assert GarbleDetector(Strategy.UNICODE_SCRIPT).score(text) >= 0.5


class TestUnicodeScriptStrategy:
    """Tests for Unicode script mixing / homoglyph detection."""

    def test_pure_latin_text(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        assert detector.predict("hello world") is False
        assert detector.predict("The Quick Brown Fox") is False

    def test_cyrillic_homoglyph(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        # Mix Cyrillic 'а' (U+0430) with Latin - looks like 'a'
        mixed = "p\u0430ypal"  # 'а' is Cyrillic
        assert detector.predict(mixed) is True

    def test_greek_homoglyph(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        # Greek 'ο' (U+03BF) looks like Latin 'o'
        mixed = "hell\u03bf"
        assert detector.predict(mixed) is True

    def test_mixed_scripts(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        # Cyrillic 'A' (U+0410) embedded inside a Latin word
        mixed = "Hello W\u0410rld"
        assert detector.predict(mixed) is True
        # Whole words in another script (e.g. Russian next to
        # English) are legitimate and must NOT be flagged
        legitimate = "\u041f\u0440\u0438\u0432\u0435\u0442 hello"
        assert detector.predict(legitimate) is False

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        for text in ["hello", "p\u0430ypal", "test"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_numbers_and_punctuation(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        # Numbers and punctuation shouldn't trigger
        assert detector.predict("Hello, World! 123") is False

    def test_disable_homoglyph_check(self):
        detector = GarbleDetector(
            Strategy.UNICODE_SCRIPT, check_homoglyphs=False
        )
        # Should not flag single homoglyphs
        mixed = "p\u0430ypal"
        proba = detector.predict_proba(mixed)
        # Still might flag for mixed scripts
        assert isinstance(proba, float)

    def test_custom_max_scripts(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT, max_scripts=3)
        # Should be more lenient about script mixing
        assert detector.predict("hello") is False

    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            GarbleDetector(Strategy.UNICODE_SCRIPT, homoglyph_threshold=0)
        with pytest.raises(ValueError):
            GarbleDetector(Strategy.UNICODE_SCRIPT, max_scripts=0)


class TestUnicodeScriptRegressions:
    """Japanese and cross-word script mixing are legitimate."""

    @pytest.mark.parametrize(
        "text",
        [
            "これは日本語のテキストです",  # kanji + kana
            "食べる",
        ],
    )
    def test_japanese_not_flagged(self, text):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        assert detector.predict_proba(text) < 0.2

    @pytest.mark.parametrize(
        "text",
        [
            "Привет hello",
            "Спасибо thanks",
        ],
    )
    def test_whole_word_foreign_text_not_flagged(self, text):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        assert detector.predict_proba(text) < 0.2

    def test_in_word_homoglyph_still_flagged(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        # Cyrillic 'а' (U+0430) inside a Latin word
        assert detector.predict_proba("pаypal") >= 0.5
