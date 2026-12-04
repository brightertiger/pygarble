"""Mojibake: replacement characters count at any length."""

import pytest

from pygarble import GarbleDetector, Strategy


@pytest.mark.parametrize("text", ["�", "a�", "ab�"])
def test_replacement_char_is_detected_regardless_of_length(text):
    detector = GarbleDetector(Strategy.MOJIBAKE)
    assert detector.score(text) >= 0.8
    assert detector.predict(text) is True


def test_replacement_check_can_be_disabled():
    detector = GarbleDetector(Strategy.MOJIBAKE, check_replacement_char=False)
    assert detector.score("a�") == 0.0


@pytest.mark.parametrize("text", ["Café crème brûlée", "Sí, señor", "NÃO É"])
def test_accented_text_is_clean(text):
    assert GarbleDetector(Strategy.MOJIBAKE).predict(text) is False


class TestMojibakeStrategy:
    """Tests for encoding corruption (mojibake) detection."""

    def test_clean_ascii_text(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        assert detector.predict("hello world") is False
        assert detector.predict("The quick brown fox") is False

    def test_mojibake_patterns(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        # Simulate UTF-8 decoded as Latin-1 (common mojibake)
        mojibake = "Caf\xc3\xa9"  # Should be "Café"
        assert detector.predict(mojibake) is True

    def test_replacement_character(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        text = "Hello \ufffd world"  # Unicode replacement char
        assert detector.predict(text) is True

    def test_high_byte_density(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        # Text with many Latin-1 supplement characters
        high_byte = "test \x80\x81\x82\x83 more"
        proba = detector.predict_proba(high_byte)
        assert proba > 0.0

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        for text in ["hello", "caf\xc3\xa9", "test\ufffd"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_short_text(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        assert detector.predict_proba("hi") == 0.0

    def test_disable_replacement_char_check(self):
        detector = GarbleDetector(
            Strategy.MOJIBAKE, check_replacement_char=False
        )
        text = "Hello \ufffd world"
        # Should not flag just for replacement char
        proba = detector.predict_proba(text)
        # May still flag for high-byte density
        assert isinstance(proba, float)

    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            GarbleDetector(Strategy.MOJIBAKE, pattern_threshold=0)
        with pytest.raises(ValueError):
            GarbleDetector(Strategy.MOJIBAKE, ratio_threshold=1.5)


class TestMojibakeRegressions:
    """Accented text is not mojibake; cp1252 mojibake is."""

    @pytest.mark.parametrize(
        "text",
        [
            "café",
            "naïve",
            "déjà vu",
            "über schön",
            "résumé",
        ],
    )
    def test_accented_text_not_flagged(self, text):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        assert detector.predict_proba(text) < 0.2
        assert detector.predict(text) is False

    @pytest.mark.parametrize(
        "text",
        [
            "cafÃ©",
            "cafÃ© rÃ©sumÃ©",
            "donâ€™t worry itâ€™s fine",
        ],
    )
    def test_real_mojibake_still_flagged(self, text):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        assert detector.predict_proba(text) >= 0.5
        assert detector.predict(text) is True
