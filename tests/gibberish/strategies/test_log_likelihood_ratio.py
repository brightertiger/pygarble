from pygarble import GarbleDetector, Strategy
from pygarble.strategies.log_likelihood_ratio import LogLikelihoodRatioStrategy


class TestLogLikelihoodRatioStrategy:
    def setup_method(self):
        self.detector = GarbleDetector(Strategy.LOG_LIKELIHOOD_RATIO)

    def test_clean_english(self):
        assert self.detector.predict("the quick brown fox") is False
        assert self.detector.predict("Hello there.") is False
        assert self.detector.predict("Meeting at 3pm tomorrow.") is False

    def test_rare_but_real_words_not_flagged(self):
        assert self.detector.predict("rhythms") is False
        assert self.detector.predict("strength") is False
        assert self.detector.predict("myths") is False

    def test_accented_text_not_flagged(self):
        assert self.detector.predict("café résumé naïve") is False

    def test_gibberish_flagged(self):
        assert self.detector.predict("xkqzv wpfjg mzxcv") is True
        assert self.detector.predict("asdkfj alskdjf") is True
        assert self.detector.predict("wqpzjx mvnbtr") is True

    def test_llr_sign_separates_classes(self):
        strategy = LogLikelihoodRatioStrategy()
        assert strategy._average_llr("the quick brown fox") > 0
        assert strategy._average_llr("xkqzv wpfjg mzxcv") < -1.0

    def test_abstains_on_too_few_bigrams(self):
        strategy = LogLikelihoodRatioStrategy()
        assert strategy.applicable("a") is False
        assert strategy.applicable("hello world") is True

    def test_empty_input(self):
        assert self.detector.predict("") is False
        assert self.detector.predict_proba("") == 0.0
