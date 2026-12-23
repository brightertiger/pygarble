from pygarble import GarbleDetector, Strategy
from pygarble.data import ENGLISH_WORDS
from pygarble.strategies.word_lookup import WordLookupStrategy


class TestWordLookupStrategy:
    """Tests for dictionary-based word lookup detection."""

    def test_valid_english_words(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        assert detector.predict("hello world") is False
        assert detector.predict("the quick brown fox") is False
        assert detector.predict("computer science") is False

    def test_unknown_words(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        assert detector.predict("xkqzv wpfjg") is True
        assert detector.predict("asdfgh qwerty") is True

    def test_mixed_valid_invalid(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        # Half valid, half invalid - should be borderline
        proba = detector.predict_proba("hello xyzzy")
        assert 0.4 <= proba <= 0.6

    def test_probability_range(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        for text in ["hello", "xyzzy", "the cat"]:
            proba = detector.predict_proba(text)
            assert 0.0 <= proba <= 1.0

    def test_all_valid_zero_probability(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        proba = detector.predict_proba("hello world")
        assert proba == 0.0

    def test_all_invalid_full_probability(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        proba = detector.predict_proba("xkqzv wpfjg " * 20)
        assert proba > 0.6

    def test_numbers_only(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        # No words to check
        assert detector.predict("12345") is False

    def test_case_insensitive(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        # Should work regardless of case
        assert detector.predict("HELLO WORLD") is False
        assert detector.predict("HeLLo WoRLd") is False


class TestWordLookupAndDataFix:
    """Junk dictionary entries removed; proper nouns dampened."""

    def test_junk_entries_removed_from_dictionary(self):
        for junk in (
            "qq",
            "zz",
            "xx",
            "jj",
            "aaaa",
            "abcd",
            "caf",
            "abcdefghijklmnopqrstuvwxyz",
        ):
            assert junk not in ENGLISH_WORDS, junk

    def test_real_short_words_kept(self):
        # Note: "a" and "i" are whitelisted but were never present in
        # the original 50K list, so only two-letter survivors are checked.
        for word in (
            "am",
            "an",
            "as",
            "at",
            "be",
            "do",
            "go",
            "if",
            "in",
            "is",
            "it",
            "of",
            "on",
            "or",
            "to",
            "we",
        ):
            assert word in ENGLISH_WORDS, word

    def test_junk_tokens_now_flagged(self):
        strategy = WordLookupStrategy()
        assert strategy.predict_proba("qq zz xx jj aaaa abcd") >= 0.5

    def test_proper_nouns_dampened(self):
        strategy = WordLookupStrategy()
        assert strategy.predict_proba("Ujjwal Srao went home") < 0.5
        assert strategy.predict_proba("Pikachu evolved") < 0.5

    def test_common_english_near_zero(self):
        strategy = WordLookupStrategy()
        assert strategy.predict_proba("the quick brown fox") < 0.2

    def test_lowercase_gibberish_still_flagged(self):
        strategy = WordLookupStrategy()
        assert strategy.predict_proba("xkqzv wpfjg mzxcv") >= 0.5

    def test_diacritics_folded_before_lookup(self):
        strategy = WordLookupStrategy()
        # café folds to cafe, which is a real dictionary word
        assert "cafe" in ENGLISH_WORDS
        assert strategy.predict_proba("café latte") == 0.0
