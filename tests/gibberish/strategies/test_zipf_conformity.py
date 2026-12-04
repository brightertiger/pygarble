from pygarble import GarbleDetector, Strategy
from pygarble.strategies.zipf_conformity import ZipfConformityStrategy


class TestZipfConformityStrategy:
    """Tests for Zipf's law conformity detection."""

    def test_valid_long_text(self):
        detector = GarbleDetector(Strategy.ZIPF_CONFORMITY)
        # Natural text with repeated function words
        text = (
            "The cat sat on the mat and the dog lay on the rug "
            "by the fire in the warm room near the big chair"
        )
        assert detector.predict(text) is False

    def test_short_text_exempt(self):
        detector = GarbleDetector(Strategy.ZIPF_CONFORMITY)
        assert detector.predict("hello world") is False
        assert detector.predict("short text here") is False

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.ZIPF_CONFORMITY)
        text = (
            "The cat sat on the mat and the dog lay on the rug "
            "by the fire in the warm room near the big chair"
        )
        proba = detector.predict_proba(text)
        assert 0.0 <= proba <= 1.0

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.ZIPF_CONFORMITY)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_all_unique_words_flagged(self):
        """30+ unique random words should be flagged."""
        detector = GarbleDetector(Strategy.ZIPF_CONFORMITY)
        # 35 unique all-alpha garbled words
        words = [
            "xkrf",
            "plmq",
            "bvzt",
            "nwsd",
            "jghc",
            "trbn",
            "mkpl",
            "wqzd",
            "lpnr",
            "fvxt",
            "qzml",
            "hkrp",
            "bntw",
            "xvfd",
            "cjmg",
            "rlwp",
            "gthx",
            "znkm",
            "vbqf",
            "djsr",
            "xtlw",
            "npfz",
            "mkcb",
            "ghvr",
            "wjqt",
            "bfrk",
            "nlgz",
            "xpcm",
            "hvtq",
            "dwrj",
            "ktsg",
            "fmqb",
            "zxwn",
            "pljr",
            "cvdh",
        ]
        proba = detector.predict_proba(" ".join(words))
        assert proba > 0.5

    def test_repeated_text_not_flagged(self):
        """Text with natural word repetition should pass."""
        detector = GarbleDetector(Strategy.ZIPF_CONFORMITY)
        text = (
            "the the the the the a a a a is is is "
            "and and or or but the a the is and the"
        )
        proba = detector.predict_proba(text)
        assert proba < 0.5


class TestZipfConformityFix:
    """All-unique real words are not gibberish without corroboration."""

    FRUITS = (
        "apple banana cherry mango papaya grape kiwi melon peach plum "
        "lion tiger bear wolf deer eagle hawk owl fox rabbit apricot "
        "fig date guava lime lemon orange pear quince berry"
    )

    def test_distinct_real_words_not_flagged(self):
        strategy = ZipfConformityStrategy()
        assert strategy.predict_proba(self.FRUITS) < 0.5
        assert strategy.predict(self.FRUITS) is False

    def test_unique_gibberish_still_flagged(self):
        strategy = ZipfConformityStrategy()
        gibberish = (
            "xkrf plmq bvzt nwsd jghc trbn mkpl wqzd lpnr fvxt qzml "
            "hkrp bntw xvfd cjmg rlwp gthx znkm vbqf djsr xtlw npfz "
            "mkcb ghvr wjqt bfrk nlgz xpcm hvtq dwrj ktsg fmqb zxwn "
            "pljr cvdh"
        )
        assert strategy.predict_proba(gibberish) > 0.5

    def test_abstains_below_min_words(self):
        strategy = ZipfConformityStrategy()
        assert strategy.applicable("hello world") is False

    def test_docstring_matches_defaults(self):
        strategy = ZipfConformityStrategy()
        assert strategy.min_words == 30
        assert strategy.ttr_threshold == 0.95
        assert strategy.hapax_threshold == 0.95
        doc = ZipfConformityStrategy.__doc__
        assert "30" in doc and "0.95" in doc
