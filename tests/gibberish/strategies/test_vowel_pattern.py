from pygarble import GarbleDetector, Strategy
from pygarble.strategies.vowel_pattern import VowelPatternStrategy


class TestVowelPatternStrategy:
    """Tests for VOWEL_PATTERN strategy."""

    def test_detects_impossible_vowel_runs(self):
        """Should detect impossibly long vowel sequences."""
        detector = GarbleDetector(Strategy.VOWEL_PATTERN)

        # Repeated same vowel (impossible in English)
        assert detector.predict("aaaaaaa") is True
        assert detector.predict("iiiiiii") is True
        assert detector.predict("eeeeeee") is True

    def test_allows_valid_vowel_sequences(self):
        """Should allow valid English vowel sequences."""
        detector = GarbleDetector(Strategy.VOWEL_PATTERN)

        # Valid sequences: eau, iou, etc.
        assert detector.predict("beautiful") is False
        assert detector.predict("queue") is False
        assert detector.predict("onomatopoeia") is False
        assert detector.predict("continuous") is False

    def test_allows_normal_text(self):
        """Should NOT flag normal English text."""
        detector = GarbleDetector(Strategy.VOWEL_PATTERN)

        assert detector.predict("The beautiful view") is False
        assert detector.predict("Audio and video") is False


class TestVowelPatternWhitelistExactMatch:
    """Bug 5: substring containment whitelisted any run containing a
    valid pattern (e.g. 'aeiouaeiou' contains 'iou')."""

    def test_long_vowel_soup_flagged(self):
        strategy = VowelPatternStrategy()
        assert strategy.predict_proba("xy aeiouaeiou") >= 0.5

    def test_vowel_run_with_valid_tail_flagged(self):
        strategy = VowelPatternStrategy()
        assert strategy.predict_proba("xy uuuuuaie") >= 0.5

    def test_legitimate_words_not_flagged(self):
        strategy = VowelPatternStrategy()
        assert strategy.predict_proba("queueing sequoia") < 0.5


class TestVowelPatternPerWordRuns:
    """Bug 6: spaces were stripped before run detection, merging vowel
    runs across word boundaries."""

    def test_adjacent_word_vowels_not_merged(self):
        strategy = VowelPatternStrategy()
        assert strategy.predict_proba("Hawaii oasis") < 0.5
