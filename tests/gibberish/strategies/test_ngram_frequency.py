from pygarble import GarbleDetector, Strategy


class TestNGramFrequencyStrategy:
    """Tests for n-gram frequency based detection."""

    def test_valid_english_text(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        assert detector.predict("hello world") is False
        assert detector.predict("the quick brown fox") is False
        assert detector.predict("programming language") is False

    def test_random_gibberish(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        assert detector.predict("xzqkjhf") is True
        assert detector.predict("bvnmxzq") is True

    def test_keyboard_mashing(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        assert detector.predict("asdfghjkl") is True

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        for text in ["hello", "xyzzy", "the cat"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_valid_text_low_probability(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        proba = detector.predict_proba("the quick brown fox")
        assert proba < 0.5

    def test_gibberish_high_probability(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        proba = detector.predict_proba("xzqkjhf")
        assert proba > 0.5

    def test_short_text(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        # Very short text should not be flagged
        assert detector.predict("hi") is False

    def test_custom_threshold(self):
        # Stricter threshold
        detector = GarbleDetector(
            Strategy.NGRAM_FREQUENCY, common_ratio_threshold=0.5
        )
        # Should be stricter about what's considered valid
        proba = detector.predict_proba("hello world")
        assert proba <= 0.5
