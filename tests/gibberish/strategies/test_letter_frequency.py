from pygarble import GarbleDetector, Strategy
from pygarble.strategies.letter_frequency import LetterFrequencyStrategy


class TestLetterFrequencyStrategy:
    """Tests for LETTER_FREQUENCY strategy."""

    def test_detects_abnormal_frequency(self):
        """Should detect text with abnormal letter frequencies."""
        detector = GarbleDetector(Strategy.LETTER_FREQUENCY)

        # Text dominated by rare letters
        assert detector.predict("jjjj qqqq xxxx zzzz jqxz") is True
        assert detector.predict("xqzjxqzjxqzjxqzjxqzj") is True

    def test_allows_normal_text(self):
        """Should NOT flag normal English text."""
        detector = GarbleDetector(Strategy.LETTER_FREQUENCY)

        assert (
            detector.predict("The quick brown fox jumps over the lazy dog")
            is False
        )
        assert (
            detector.predict("Python is a great programming language") is False
        )
        assert (
            detector.predict(
                "This is a normal sentence with typical letter distribution"
            )
            is False
        )

    def test_handles_short_text(self):
        """Short text should not be flagged."""
        detector = GarbleDetector(Strategy.LETTER_FREQUENCY)

        # Short text has naturally noisy frequency
        assert detector.predict("xyz") is False
        assert detector.predict("quick") is False


NORMAL_PARAGRAPH = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant mountains. Children play in the park as birds sing "
    "their evening songs. A gentle breeze carries the scent of blooming "
    "flowers across the quiet neighborhood streets tonight."
)


class TestLetterFrequencyRareLetters:
    """Bug 11: letters with expected count < 1 were skipped, so a
    surplus of j/x/q/z in short text contributed nothing."""

    def test_rare_letter_surplus_registers(self):
        strategy = LetterFrequencyStrategy()
        low = strategy.predict_proba(
            "the quick brown fox jumps over the lazy dog"
        )
        high = strategy.predict_proba("jxqz jjxx qqzz jxjx zqzq jxqz")
        assert high > low
        assert high >= 0.5

    def test_normal_sentences_stay_low(self):
        strategy = LetterFrequencyStrategy()
        assert strategy.predict_proba(NORMAL_PARAGRAPH) < 0.3
        assert (
            strategy.predict_proba(
                "The quick brown fox jumps over the lazy dog every day"
            )
            < 0.3
        )
