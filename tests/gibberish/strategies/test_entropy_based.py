import pytest

from pygarble import GarbleDetector, Strategy


class TestEntropyBasedFix:
    """Short common words must not be flagged; the tiny common-bigram set
    was replaced with the real bigram model and entropy is normalized
    against expected English entropy."""

    @pytest.mark.parametrize(
        "text", ["dog", "sun", "run", "day", "big fluffy dog"]
    )
    def test_common_words_not_flagged(self, text):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        assert detector.predict_proba(text) < 0.5
        assert detector.predict(text) is False

    @pytest.mark.parametrize("text", ["xkjq zvwp qmfg", "aaaaaaaaaa"])
    def test_gibberish_still_flagged(self, text):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        assert detector.predict_proba(text) >= 0.5
        assert detector.predict(text) is True

    def test_gibberish_scores_above_normal_text(self):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        assert detector.predict_proba(
            "xkjq zvwp qmfg"
        ) > detector.predict_proba("big fluffy dog")
