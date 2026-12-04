from pygarble import GarbleDetector, Strategy


class TestBatchThreads:
    def test_batch_with_threads(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threads=2)
        texts = ["hello world"] * 20
        results = detector.predict(texts)
        assert len(results) == 20

    def test_batch_proba_with_threads(self):
        detector = GarbleDetector(Strategy.ENTROPY_BASED, threads=2)
        texts = ["hello world", "aaaaaaa"] * 10
        probas = detector.predict_proba(texts)
        assert len(probas) == 20
        assert all(0.0 <= p <= 1.0 for p in probas)


class TestBatchProcessingMarkovNgramWord:
    """Test batch processing with new strategies."""

    def test_markov_chain_batch(self):
        detector = GarbleDetector(Strategy.MARKOV_CHAIN)
        texts = ["hello world", "asdfghjkl", "the cat"]
        results = detector.predict(texts)
        assert isinstance(results, list)
        assert len(results) == 3
        assert results[0] is False  # hello world
        assert results[1] is True  # asdfghjkl
        assert results[2] is False  # the cat

    def test_ngram_frequency_batch(self):
        detector = GarbleDetector(Strategy.NGRAM_FREQUENCY)
        texts = ["hello world", "xzqkjhf", "the cat"]
        results = detector.predict(texts)
        assert isinstance(results, list)
        assert len(results) == 3

    def test_word_lookup_batch(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        texts = ["hello", "xyzzy", "world"]
        results = detector.predict(texts)
        assert results == [False, True, False]


class TestNewStrategiesBatch:
    """Test batch processing with v0.4.0 strategies."""

    def test_mojibake_batch(self):
        detector = GarbleDetector(Strategy.MOJIBAKE)
        texts = ["hello", "caf\xc3\xa9", "world"]
        results = detector.predict(texts)
        assert isinstance(results, list)
        assert len(results) == 3
        assert results[0] is False
        assert results[1] is True
        assert results[2] is False

    def test_pronounceability_batch(self):
        detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
        texts = ["hello world", "xkcd qwfp", "the cat"]
        results = detector.predict(texts)
        assert isinstance(results, list)
        assert len(results) == 3

    def test_unicode_script_batch(self):
        detector = GarbleDetector(Strategy.UNICODE_SCRIPT)
        texts = ["hello", "p\u0430ypal", "world"]
        results = detector.predict(texts)
        assert results == [False, True, False]


class TestBatchProcessingPrecision:
    """Test batch processing for new strategies."""

    def test_batch_predict(self):
        """Should handle batch predictions."""
        strategies = [
            Strategy.BIGRAM_PROBABILITY,
            Strategy.LETTER_POSITION,
            Strategy.CONSONANT_SEQUENCE,
            Strategy.VOWEL_PATTERN,
            Strategy.LETTER_FREQUENCY,
            Strategy.RARE_TRIGRAM,
        ]

        texts = [
            "Normal text here",
            "Another normal sentence",
            "xjqzxjqz",  # Garbled
            "Hello world",
        ]

        for strategy in strategies:
            detector = GarbleDetector(strategy)
            results = detector.predict(texts)

            assert isinstance(results, list)
            assert len(results) == len(texts)
            # First, second, and fourth should be normal (False)
            assert results[0] is False
            assert results[1] is False
            assert results[3] is False

    def test_batch_predict_proba(self):
        """Should handle batch probability predictions."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)

        texts = ["Normal text", "xjqzxjqz"]
        probas = detector.predict_proba(texts)

        assert isinstance(probas, list)
        assert len(probas) == 2
        assert 0.0 <= probas[0] <= 1.0
        assert 0.0 <= probas[1] <= 1.0
