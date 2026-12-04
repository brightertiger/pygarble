from pygarble import GarbleDetector, Strategy


class TestMarkovChainStrategy:
    """Tests for Markov chain based detection."""

    def test_valid_english_text(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        assert detector.predict("hello world") is False
        assert detector.predict("the quick brown fox") is False
        assert detector.predict("natural language processing") is False

    def test_keyboard_mashing(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        assert detector.predict("asdfghjkl") is True
        assert detector.predict("qwertyuiop") is True
        assert detector.predict("zxcvbnm") is True

    def test_random_gibberish(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        assert detector.predict("xzqkjhf") is True
        assert detector.predict("bvnmxzq") is True

    def test_repeated_characters(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        assert detector.predict("aaaaaaaaa") is True

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        for text in ["hello", "asdfgh", "the cat sat"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_valid_text_low_probability(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        proba = detector.predict_proba("hello world")
        assert proba < 0.5

    def test_gibberish_high_probability(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        proba = detector.predict_proba("xzqkjhf")
        assert proba > 0.5

    def test_custom_threshold(self):
        # More permissive threshold
        detector = GarbleDetector(
            Strategy.MARKOV_CHAIN, threshold_per_char=-6.0
        )
        # Should be more lenient
        proba = detector.predict_proba("qwerty")
        assert proba < 0.9  # Should be lower with more permissive threshold
