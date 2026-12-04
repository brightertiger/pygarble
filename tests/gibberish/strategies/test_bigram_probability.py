import pytest

from pygarble import GarbleDetector, Strategy


class TestBigramProbabilityStrategy:
    """Tests for BIGRAM_PROBABILITY strategy."""

    def test_detects_impossible_bigrams(self):
        """Should detect text with impossible letter combinations."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)

        # Text with impossible bigrams (qx, jj, xz, etc.)
        assert detector.predict("qxjjxz") is True
        assert detector.predict("bxcxdx") is True

    def test_allows_normal_text(self):
        """Should NOT flag normal English text."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)

        # Normal sentences
        assert detector.predict("The quick brown fox jumps") is False
        assert detector.predict("Hello world") is False
        assert detector.predict("Python programming") is False
        assert detector.predict("Machine learning") is False

    def test_allows_typos(self):
        """Should tolerate common typos."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)

        # Text with typos
        assert detector.predict("teh quick brown fox") is False
        assert detector.predict("recieve the package") is False
        assert detector.predict("definately going") is False

    def test_allows_unusual_but_valid_words(self):
        """Should allow unusual but valid English words."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)

        # Unusual but valid words
        assert detector.predict("rhythms") is False
        assert detector.predict("strengths") is False
        assert detector.predict("sphinx") is False

    def test_empty_and_short_text(self):
        """Should handle empty and very short text."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)

        assert detector.predict("") is False
        assert detector.predict("a") is False
        assert detector.predict("ab") is False


class TestBigramProbabilityFix:
    """Real English bigrams (sq, nj, nx, fj, dj, hh, ww, gz, kg) must not
    be treated as impossible, and bigrams must not span word boundaries."""

    @pytest.mark.parametrize(
        "text", ["lynx", "sqft", "50 sq ft", "enjoy", "banjo"]
    )
    def test_real_words_not_flagged(self, text):
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)
        assert detector.predict_proba(text) < 0.5
        assert detector.predict(text) is False

    @pytest.mark.parametrize(
        "text",
        ["fjord", "zigzag", "withhold", "adjust", "anxiety", "savvy", "www"],
    )
    def test_more_real_words_not_flagged(self, text):
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)
        assert detector.predict(text) is False

    def test_no_bigrams_across_word_boundaries(self):
        # "of fjords" would previously form "ff" across the boundary;
        # cross-word pairs must never count.
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)
        assert detector.predict("radio jazz") is False  # "oj" never forms

    def test_gibberish_still_flagged(self):
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)
        assert detector.predict_proba("qxjjxz zzqp xjq") >= 0.5
        assert detector.predict("qxjjxz zzqp xjq") is True
