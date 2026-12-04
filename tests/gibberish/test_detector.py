import pytest

from pygarble import GarbleDetector, Strategy


class TestGarbleDetector:
    def test_init_with_strategy(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        assert detector.strategy == Strategy.WORD_LOOKUP
        assert detector.kwargs == {}

    def test_init_with_kwargs(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, min_word_length=5)
        assert detector.strategy == Strategy.WORD_LOOKUP
        assert detector.kwargs == {"min_word_length": 5}

    def test_init_with_threshold(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threshold=0.3)
        assert detector.threshold == 0.3

    def test_init_with_threshold_and_kwargs(self):
        detector = GarbleDetector(
            Strategy.WORD_LOOKUP, threshold=0.7, min_word_length=5
        )
        assert detector.threshold == 0.7
        assert detector.kwargs == {"min_word_length": 5}

    def test_predict_single_string(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        result = detector.predict("aaaaaaa")
        assert isinstance(result, bool)

    def test_predict_list_of_strings(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        texts = ["aaaaaaa", "normal text", "bbbbbbb"]
        results = detector.predict(texts)
        assert isinstance(results, list)
        assert len(results) == 3
        assert all(isinstance(r, bool) for r in results)

    def test_predict_invalid_input(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        with pytest.raises(TypeError):
            detector.predict(123)

    def test_predict_proba_single_string(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        result = detector.predict_proba("aaaaaaa")
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0

    def test_predict_proba_list_of_strings(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        texts = ["aaaaaaa", "normal text", "bbbbbbb"]
        results = detector.predict_proba(texts)
        assert isinstance(results, list)
        assert len(results) == 3
        assert all(isinstance(r, float) and 0.0 <= r <= 1.0 for r in results)

    def test_predict_proba_invalid_input(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        with pytest.raises(TypeError):
            detector.predict_proba(123)

    def test_predict_with_threshold(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threshold=0.3)
        proba = detector.predict_proba("aaaaaaa")
        prediction = detector.predict("aaaaaaa")
        assert prediction == (proba >= 0.3)

    def test_not_implemented_strategy(self):
        from enum import Enum

        class UnsupportedStrategy(Enum):
            UNSUPPORTED = "unsupported"

        with pytest.raises(NotImplementedError):
            GarbleDetector(UnsupportedStrategy.UNSUPPORTED)


class TestStrategies:
    def test_pattern_matching_detector(self):
        detector = GarbleDetector(Strategy.PATTERN_MATCHING, threshold=0.2)
        assert detector.predict("AAAAA") is True
        assert detector.predict("asdfghjkl") is True
        assert detector.predict("normal text") is False

    def test_entropy_based_detector(self):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        assert detector.predict("aaaaaaa") is True
        assert detector.predict("normal text") is False

    def test_pattern_matching_proba(self):
        detector = GarbleDetector(Strategy.PATTERN_MATCHING)
        proba_pattern = detector.predict_proba("AAAAA")
        proba_normal = detector.predict_proba("normal text")
        assert proba_pattern > proba_normal
        assert 0.0 <= proba_pattern <= 1.0
        assert 0.0 <= proba_normal <= 1.0

    def test_entropy_based_proba(self):
        detector = GarbleDetector(Strategy.ENTROPY_BASED)
        proba_repeated = detector.predict_proba("aaaaaaa")
        proba_diverse = detector.predict_proba("normal text")
        assert proba_repeated > proba_diverse
        assert 0.0 <= proba_repeated <= 1.0
        assert 0.0 <= proba_diverse <= 1.0


class TestStrategy:
    def test_strategy_enum_values(self):
        assert Strategy.PATTERN_MATCHING.value == "pattern_matching"
        assert Strategy.ENTROPY_BASED.value == "entropy_based"
        assert Strategy.VOWEL_RATIO.value == "vowel_ratio"

    def test_strategy_enum_size(self):
        assert len(Strategy) == 34


class TestCoreFunctionality:
    def test_basic_import(self):
        from pygarble import GarbleDetector, Strategy

        assert GarbleDetector is not None
        assert Strategy is not None

    def test_all_strategies_importable(self):
        from pygarble.strategies import (
            EntropyBasedStrategy,
            MarkovChainStrategy,
            PatternMatchingStrategy,
            WordLookupStrategy,
        )

        assert PatternMatchingStrategy is not None
        assert EntropyBasedStrategy is not None
        assert MarkovChainStrategy is not None
        assert WordLookupStrategy is not None
