import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy


class TestValidation:
    def test_threshold_validation_low(self):
        with pytest.raises(ValueError, match="threshold must be"):
            GarbleDetector(Strategy.WORD_LOOKUP, threshold=-0.1)

    def test_threshold_validation_high(self):
        with pytest.raises(ValueError, match="threshold must be"):
            GarbleDetector(Strategy.WORD_LOOKUP, threshold=1.5)

    def test_threshold_validation_edge_low(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threshold=0.0)
        assert detector.threshold == 0.0

    def test_threshold_validation_edge_high(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP, threshold=1.0)
        assert detector.threshold == 1.0

    def test_threads_validation(self):
        with pytest.raises(ValueError, match="threads must be"):
            GarbleDetector(Strategy.WORD_LOOKUP, threads=0)

    def test_threads_validation_negative(self):
        with pytest.raises(ValueError, match="threads must be"):
            GarbleDetector(Strategy.WORD_LOOKUP, threads=-1)


class TestInputTypeValidation:
    def test_predict_invalid_type_int(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        with pytest.raises(TypeError, match="must be a string"):
            detector.predict(123)

    def test_predict_invalid_type_dict(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        with pytest.raises(TypeError, match="must be a string"):
            detector.predict({"text": "hello"})

    def test_predict_proba_invalid_type(self):
        detector = GarbleDetector(Strategy.WORD_LOOKUP)
        with pytest.raises(TypeError, match="must be a string"):
            detector.predict_proba(123)

    def test_ensemble_predict_invalid_type(self):
        detector = EnsembleDetector()
        with pytest.raises(TypeError, match="must be a string"):
            detector.predict(123)


def test_applicable_enforces_max_input_length():
    # F10: same limit as analyze/predict.
    detector = GarbleDetector("markov_chain", max_input_length=10)
    with pytest.raises(ValueError, match="max_input_length"):
        detector.applicable("a fairly long sentence of text")
