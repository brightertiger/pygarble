from pygarble import GarbleDetector, Strategy


class TestKeyboardAdjacencyStrategy:
    def setup_method(self):
        self.detector = GarbleDetector(Strategy.KEYBOARD_ADJACENCY)

    def test_keyboard_mash_flagged(self):
        assert self.detector.predict("asdfgh jklqwe") is True
        assert self.detector.predict("qwertyuiop") is True
        assert self.detector.predict("zxcvbnm asdfghjkl") is True

    def test_dictionary_words_exempt(self):
        # "typewriter" is entirely top-row; the dictionary exemption
        # must keep it clean
        assert self.detector.predict("typewriter repairs") is False
        assert self.detector.predict("sweater weather") is False

    def test_normal_text_not_flagged(self):
        assert self.detector.predict("the quick brown fox") is False
        assert self.detector.predict("Hello there, how are you?") is False

    def test_non_mash_gibberish_not_its_job(self):
        # Random consonants are not physical mash; other strategies
        # cover them
        assert self.detector.predict_proba("xkqzv wpfjg") == 0.0

    def test_empty_input(self):
        assert self.detector.predict("") is False


def test_ids_with_digit_runs_are_not_mashing():
    from pygarble import EnsembleDetector

    detector = EnsembleDetector()
    for text in [
        "see IMG20231204 attached",
        "invoice INV20240115 is due",
        "ref txn1234567 confirmed",
        "DSC00012345.jpg",
    ]:
        assert detector.predict(text) is False, text
    for text in ["asdfgh", "qwertyuiop", "zxcvbnm", "asdfjkl;"]:
        assert detector.predict(text) is True, text
