from pygarble import GarbleDetector, Strategy
from pygarble.strategies.consonant_sequence import ConsonantSequenceStrategy


class TestConsonantSequenceStrategy:
    """Tests for CONSONANT_SEQUENCE strategy."""

    def test_detects_impossible_consonant_runs(self):
        """Should detect impossibly long consonant sequences."""
        detector = GarbleDetector(Strategy.CONSONANT_SEQUENCE)

        # 7+ consonants in a row is impossible
        assert detector.predict("bcdfghjklmn") is True
        assert detector.predict("xyzpqrstv") is True

    def test_allows_valid_consonant_clusters(self):
        """Should allow valid English consonant clusters."""
        detector = GarbleDetector(Strategy.CONSONANT_SEQUENCE)

        # Valid clusters: str, scr, ngths, etc.
        assert detector.predict("strengths") is False
        assert detector.predict("scratch") is False
        assert detector.predict("twelfths") is False

    def test_allows_normal_text(self):
        """Should NOT flag normal English text."""
        detector = GarbleDetector(Strategy.CONSONANT_SEQUENCE)

        assert detector.predict("The strength of the string") is False
        assert detector.predict("Christmas presents") is False


class TestConsonantSequenceAllCaps:
    """Bug 4: every all-caps word was exempted as an acronym, making
    shouted gibberish invisible."""

    def test_long_uppercase_gibberish_flagged(self):
        strategy = ConsonantSequenceStrategy()
        assert strategy.predict_proba("XKCDQRTZPLM BLAH") >= 0.5

    def test_real_acronyms_not_flagged(self):
        strategy = ConsonantSequenceStrategy()
        assert strategy.predict_proba("NASA FBI HTTP") < 0.5

    def test_lowercase_equivalent_still_flagged(self):
        strategy = ConsonantSequenceStrategy()
        assert strategy.predict_proba("xkcdqrtzplm blah") >= 0.5
