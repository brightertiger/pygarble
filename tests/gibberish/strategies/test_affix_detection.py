from pygarble import GarbleDetector, Strategy
from pygarble.strategies.affix_detection import AffixDetectionStrategy


class TestAffixDetectionStrategy:
    """Tests for affix detection."""

    def test_valid_english_text(self):
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        assert (
            detector.predict(
                "The programming language is incredibly powerful and usable"
            )
            is False
        )

    def test_short_text_exempt(self):
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        assert detector.predict("cat dog run") is False
        assert detector.predict("xkrf plmq") is False

    def test_short_words_exempt(self):
        """Words shorter than min_word_length should be excluded."""
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        # All words < 4 chars -> no analyzable words -> exempt
        assert detector.predict("cat dog run sit eat the and") is False

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        for text in ["understanding programming", "xkrf plmq bvzt nwsd"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_empty_string(self):
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        assert detector.predict("") is False
        assert detector.predict_proba("") == 0.0

    def test_words_with_affixes_pass(self):
        """Text with common affixes should not be flagged."""
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        proba = detector.predict_proba(
            "The unbelievable transformation was incredibly"
            " powerful and meaningful for everyone involved"
        )
        assert proba < 0.5

    def test_garbled_long_words(self):
        """Many long garbled words without affixes should be flagged.

        Zero affixes is a weak signal on its own (legitimate name lists
        also lack affixes), so it only reaches the decision threshold
        with 20+ analyzable words.
        """
        detector = GarbleDetector(Strategy.AFFIX_DETECTION)
        proba = detector.predict_proba(
            "xkrfm plmqn bvztk nwsdr jghcm"
            " trbnp mkplw wqzdl lpnrx fvxtb"
            " qzvxm wplkt nbrfd gxzcq hjklv"
            " mtpwz rqxvb dfzkn cvbxm lpzqt"
        )
        assert proba >= 0.5


class TestAffixDetectionGibberish:
    """Bug 8: one suffix-lookalike among 20 gibberish words dropped the
    score to a hard 0.0."""

    GIBBERISH_20 = (
        "rekxqz vbnmpo zxqwer jklmwe pqzxcv mnbvcx qwertz plkjhg "
        "zaqwsx cderfv bgtyhn mjuikl polkmn qazwsx edcrfv tgbyhn "
        "ujmikl olpqaz wsxedc rfvtgb"
    )

    def test_twenty_word_gibberish_flagged(self):
        strategy = AffixDetectionStrategy()
        assert strategy.predict_proba(self.GIBBERISH_20) >= 0.5

    def test_suffix_lookalike_needs_plausible_stem(self):
        strategy = AffixDetectionStrategy()
        # 'zxqwer' ends in 'er' but its stem has no vowel
        assert strategy._has_affix("zxqwer") is False
        assert strategy._has_affix("water") is True


class TestAffixDetectionWeakSignalCap:
    """Bug 9: legitimate zero-affix text (name lists) scored 0.65."""

    NAMES = (
        "John Smith from Texas met Mary Jones near Boston "
        "with Frank Adams today"
    )

    def test_name_list_not_flagged(self):
        strategy = AffixDetectionStrategy()
        assert strategy.predict_proba(self.NAMES) < 0.5

    def test_normal_text_still_passes(self):
        strategy = AffixDetectionStrategy()
        assert (
            strategy.predict_proba(
                "The programming language is incredibly powerful and usable"
            )
            < 0.5
        )

    def test_applicable_requires_min_words(self):
        strategy = AffixDetectionStrategy()
        assert strategy.applicable("cat dog run") is False
        assert strategy.applicable(self.NAMES) is True
