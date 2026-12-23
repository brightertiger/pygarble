"""WordAnomaly: dictionary acronyms are not anomalies."""

import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy
from pygarble.strategies.word_anomaly import WordAnomalyStrategy


@pytest.mark.parametrize(
    "text",
    [
        "Please enable DHCP on the router",
        "Our auditor is KPMG",
        "Watch it on HGTV tonight",
        "Use JDBC to connect",
    ],
)
def test_dictionary_acronyms_are_clean(text):
    assert GarbleDetector(Strategy.WORD_ANOMALY).predict(text) is False
    assert EnsembleDetector().predict(text) is False


def test_single_mashed_token_still_registers():
    detector = GarbleDetector(Strategy.WORD_ANOMALY)
    assert detector.predict("order confirmed asdkjfhq thanks") is True
    assert detector.predict("order confirmed successfully thanks") is False


def test_one_bad_word_counts_for_less_in_a_longer_text():
    detector = GarbleDetector(Strategy.WORD_ANOMALY)
    short = detector.score("order confirmed asdkjfhq thanks")
    long = detector.score("order confirmed asdkjfhq thanks " + "a lot " * 40)
    assert short > long > 0.5


def test_structured_only_text_is_not_applicable():
    detector = GarbleDetector(Strategy.WORD_ANOMALY)
    result = detector.analyze("https://example.com/a1b2 12345 v2.0")
    assert result.status == "insufficient_evidence"


class TestWordAnomalyStrategy:
    def setup_method(self):
        self.detector = GarbleDetector(Strategy.WORD_ANOMALY)

    def test_clean_english(self):
        assert self.detector.predict("order confirmed successfully") is False
        assert (
            self.detector.predict("She sells seashells by the seashore.")
            is False
        )

    def test_single_garbage_token_in_valid_sentence(self):
        # The headline use case: text-level averages dilute this away
        assert self.detector.predict("order confirmed asdkjfhq thanks") is True

    def test_all_gibberish(self):
        assert self.detector.predict("xkqzv wpfjg mzxcv") is True
        assert self.detector.predict_proba("xkqzv wpfjg mzxcv") > 0.9

    def test_rare_real_words_not_anomalous(self):
        strategy = WordAnomalyStrategy()
        for word in ("rhythms", "strength", "pneumonia", "sixths"):
            assert (
                strategy._word_log_prob(word)
                >= strategy.word_log_prob_threshold
            )

    def test_abstains_without_scoreable_words(self):
        strategy = WordAnomalyStrategy()
        assert strategy.applicable("a be to") is False
        assert strategy.applicable("hello world") is True

    def test_empty_input(self):
        assert self.detector.predict("") is False
