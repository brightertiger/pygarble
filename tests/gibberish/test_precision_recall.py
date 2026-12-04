import pytest

from pygarble import GarbleDetector, Strategy


class TestHighPrecisionOnRealText:
    """
    Integration tests verifying high precision on realistic text samples.
    All new strategies should NOT flag these as garbled.
    """

    VALID_TEXTS = [
        # Normal sentences
        "The quick brown fox jumps over the lazy dog.",
        "Python is a versatile programming language.",
        "Machine learning algorithms process data.",
        # Technical text
        "HTTP/HTTPS protocols use TCP/IP stack.",
        "The API returns JSON responses.",
        "Run npm install to get dependencies.",
        # Text with typos (should NOT be flagged)
        "Recieve the pacakge tommorrow.",
        "The definately occured today.",
        "Seperate the peices carefully.",
        # Unusual but valid words
        "The rhythm of the sphinx.",
        "Strengths and twelfths measured.",
        "Onomatopoeia is beautiful.",
        # Proper nouns
        "Microsoft and Google compete.",
        "Dr. Johnson visited NYC.",
        # All caps (valid)
        "THIS IS IMPORTANT",
        "URGENT MESSAGE HERE",
    ]

    @pytest.mark.parametrize("text", VALID_TEXTS)
    def test_bigram_precision(self, text):
        """BIGRAM_PROBABILITY should not flag valid text."""
        detector = GarbleDetector(Strategy.BIGRAM_PROBABILITY)
        assert detector.predict(text) is False, f"False positive on: {text}"

    @pytest.mark.parametrize("text", VALID_TEXTS)
    def test_letter_position_precision(self, text):
        """LETTER_POSITION should not flag valid text."""
        detector = GarbleDetector(Strategy.LETTER_POSITION)
        assert detector.predict(text) is False, f"False positive on: {text}"

    @pytest.mark.parametrize("text", VALID_TEXTS)
    def test_consonant_sequence_precision(self, text):
        """CONSONANT_SEQUENCE should not flag valid text."""
        detector = GarbleDetector(Strategy.CONSONANT_SEQUENCE)
        assert detector.predict(text) is False, f"False positive on: {text}"

    @pytest.mark.parametrize("text", VALID_TEXTS)
    def test_vowel_pattern_precision(self, text):
        """VOWEL_PATTERN should not flag valid text."""
        detector = GarbleDetector(Strategy.VOWEL_PATTERN)
        assert detector.predict(text) is False, f"False positive on: {text}"

    @pytest.mark.parametrize("text", VALID_TEXTS)
    def test_letter_frequency_precision(self, text):
        """LETTER_FREQUENCY should not flag valid text."""
        detector = GarbleDetector(Strategy.LETTER_FREQUENCY)
        assert detector.predict(text) is False, f"False positive on: {text}"

    @pytest.mark.parametrize("text", VALID_TEXTS)
    def test_rare_trigram_precision(self, text):
        """RARE_TRIGRAM should not flag valid text."""
        detector = GarbleDetector(Strategy.RARE_TRIGRAM)
        assert detector.predict(text) is False, f"False positive on: {text}"


class TestRecallOnGarbledText:
    """
    Tests verifying that strategies DO detect actual garbled text.
    """

    GARBLED_TEXTS = [
        "xjqzxjqzxjqz",  # Impossible bigrams and trigrams
        "bxcxdxfxgx",  # Impossible bigrams
        "jjjkkkqqq",  # Invalid doubles
        "aaaaaeeeeeiiiii",  # Invalid vowel runs
        "qqqxxx",  # Invalid doubles and rare letters
    ]

    def test_at_least_some_detection(self):
        """At least some strategies should flag each garbled text."""
        strategies = [
            Strategy.BIGRAM_PROBABILITY,
            Strategy.CONSONANT_SEQUENCE,
            Strategy.VOWEL_PATTERN,
            Strategy.LETTER_FREQUENCY,
            Strategy.RARE_TRIGRAM,
        ]

        for text in self.GARBLED_TEXTS:
            detections = 0
            for strategy in strategies:
                detector = GarbleDetector(strategy)
                if detector.predict(text):
                    detections += 1

            # At least 1 strategy should flag each garbled text
            # (being conservative to match high-precision design)
            assert detections >= 1, f"No strategies flagged: {text}"


class TestHighPrecisionWordLevel:
    """Ensure no false positives on valid English text."""

    VALID_TEXTS = [
        "The quick brown fox jumps over the lazy dog",
        "Python is a great programming language",
        "I have been to the store and back again",
        "She was reading a book in the library",
        "We are going to be late for the meeting",
        "The United States of America is a country",
        "It is important to understand the problem",
        "He said that he would be there on time",
        "Natural language processing is fascinating",
        "The best way to learn is by doing it yourself",
    ]

    @pytest.mark.parametrize(
        "strategy",
        [
            Strategy.FUNCTION_WORD_DENSITY,
            Strategy.WORD_COLLOCATION,
        ],
    )
    def test_no_false_positives(self, strategy):
        detector = GarbleDetector(strategy)
        for text in self.VALID_TEXTS:
            assert (
                detector.predict(text) is False
            ), f"{strategy.value} flagged valid text: {text!r}"

    @pytest.mark.parametrize(
        "strategy",
        [
            Strategy.FUNCTION_WORD_DENSITY,
            Strategy.WORD_COLLOCATION,
        ],
    )
    def test_low_probability_on_valid(self, strategy):
        detector = GarbleDetector(strategy)
        for text in self.VALID_TEXTS:
            proba = detector.predict_proba(text)
            assert (
                proba < 0.5
            ), f"{strategy.value} gave {proba:.2f} for: {text!r}"
