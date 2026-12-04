from pygarble import GarbleDetector, Strategy


class TestWordCollocationStrategy:
    """Tests for word collocation detection."""

    def test_valid_english_text(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        assert (
            detector.predict("It is going to be a long day for the team")
            is False
        )

    def test_short_text_exempt(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        assert detector.predict("hello world") is False
        assert detector.predict("xkrf plmq") is False

    def test_garbled_text(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        assert (
            detector.predict(
                "xkrf plmq bvzt nwsd jghc trbn mkpl wqzd lpnr fvxt qzml hkrp "
                "vbnt dfrk zxqw ptlm grwn hcvb jkfd smtq"
            )
            is True
        )

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        for text in [
            "It is going to be a long day",
            "xkrf plmq bvzt nwsd jghc",
        ]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_valid_text_low_probability(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        proba = detector.predict_proba("The cat sat on the mat in the room")
        assert proba < 0.5

    def test_garbled_high_probability(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        proba = detector.predict_proba(
            "xkrf plmq bvzt nwsd jghc trbn mkpl wqzd lpnr fvxt qzml hkrp "
            "vbnt dfrk zxqw ptlm grwn hcvb jkfd smtq"
        )
        assert proba > 0.5

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_short_garbled_below_threshold(self):
        """Short garbled text should score below 0.5."""
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        proba = detector.predict_proba("xkrf plmq bvzt nwsd jghc trbn mkpl")
        assert proba < 0.5


class TestWordCollocationRegressions:
    """Name lists / headlines are collocation-free but legitimate."""

    NAME_LIST = (
        "John Smith Mary Johnson Robert Williams Patricia Brown "
        "Michael Davis Linda Miller William Wilson Elizabeth Moore "
        "David Taylor Barbara Anderson"
    )
    HEADLINE = (
        "Fed Signals Rate Cuts While Markets Rally Sharply Amid "
        "Renewed Investor Optimism Over Global Trade Talks "
        "Progress Report Today"
    )

    def test_name_list_not_flagged(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        assert detector.predict_proba(self.NAME_LIST) < 0.5

    def test_headline_not_flagged(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        assert detector.predict_proba(self.HEADLINE) < 0.5

    def test_contractions_stay_whole(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        text = (
            "don't worry it's fine because they will not be there "
            "until later tonight anyway my friend"
        )
        assert detector.predict_proba(text) < 0.5

    def test_gibberish_still_flagged(self):
        detector = GarbleDetector(Strategy.WORD_COLLOCATION)
        text = (
            "xkrf plmq bvzt nwsd jghc trbn mkpl wqzd lpnr fvxt "
            "qzml hkrp vbnt dfrk zxqw ptlm grwn hcvb jkfd smtq"
        )
        assert detector.predict_proba(text) >= 0.5

    def test_applicable_gates_short_text(self):
        from pygarble.strategies.word_collocation import (
            WordCollocationStrategy,
        )

        strategy = WordCollocationStrategy()
        assert strategy.applicable("hello world") is False
        assert (
            strategy.applicable("one two three four five six seven eight")
            is True
        )
