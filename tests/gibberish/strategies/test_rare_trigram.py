from pygarble import GarbleDetector, Strategy
from pygarble.strategies.rare_trigram import RareTrigramStrategy


class TestRareTrigramStrategy:
    """Tests for RARE_TRIGRAM strategy."""

    def test_detects_impossible_trigrams(self):
        """Should detect text with impossible trigrams."""
        detector = GarbleDetector(Strategy.RARE_TRIGRAM)

        # Impossible trigrams: jjj, qqq, xqz, etc.
        assert detector.predict("jjjqqq") is True
        assert detector.predict("xqzjxq") is True

    def test_allows_normal_text(self):
        """Should NOT flag normal English text."""
        detector = GarbleDetector(Strategy.RARE_TRIGRAM)

        assert detector.predict("The quick brown fox") is False
        assert detector.predict("Strength and wisdom") is False
        assert detector.predict("Through the threshold") is False

    def test_allows_unusual_valid_words(self):
        """Should allow unusual but valid English words."""
        detector = GarbleDetector(Strategy.RARE_TRIGRAM)

        # These have unusual trigrams but are valid
        assert detector.predict("rhythms and myths") is False
        assert detector.predict("Czech and quirky") is False


class TestRareTrigramFix:
    """www/xxx are real tokens; trigrams stay within words."""

    def test_web_address_not_flagged(self):
        strategy = RareTrigramStrategy()
        assert strategy.predict_proba("visit www xxx com") < 0.5
        assert strategy.predict("visit www xxx com") is False

    def test_gibberish_still_detected(self):
        strategy = RareTrigramStrategy()
        assert strategy.predict_proba("qxzqxz jqxwv") >= 0.5

    def test_trigrams_do_not_cross_word_boundaries(self):
        strategy = RareTrigramStrategy()
        # "zux" + "jqu": crossing the boundary would form "xjq"/"jqu"
        # style phantom trigrams; within-word there are no impossible ones
        assert strategy.predict_proba("relax jaunt quiz oxen") == 0.0

    def test_impossible_doubles_still_flagged(self):
        strategy = RareTrigramStrategy()
        assert strategy.predict("jjjqqq") is True
        assert strategy.predict("xqzjxq") is True
