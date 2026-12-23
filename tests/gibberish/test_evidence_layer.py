"""What the shared layer promises: the same verdict for the same text."""

import pickle

from pygarble import EnsembleDetector, GarbleDetector
from pygarble.strategies import BaseStrategy, VowelRatioStrategy


def test_invisible_edits_do_not_move_scores_and_spans_stay_original():
    plain = "please don't send xqzvkjw to the café today"
    edited = (
        "please don\u2019t send xq\u200bzv\u00adkjw to the cafe\u0301 today"
    )
    for detector in (EnsembleDetector(), GarbleDetector("word_anomaly")):
        assert detector.score(edited) == detector.score(plain) > 0
        for span in detector.analyze(edited).spans:
            assert edited[span.start : span.end] == "xq\u200bzv\u00adkjw"
        accented = "please send xqzvkjwe\u0301 now"
        for span in detector.analyze(accented).spans:
            assert accented[span.start : span.end] == "xqzvkjwe\u0301"


def test_damage_lists_the_damaged_characters():
    text = "CafÃ© menu is bad\x00 and lost \ufffd data"
    damage = EnsembleDetector().analyze(text).damage
    assert [(text[s.start : s.end], s.reason) for s in damage] == [
        ("Ã©", "mojibake_sequence"),
        ("\x00", "control_or_decoding_artifact"),
        ("\ufffd", "control_or_decoding_artifact"),
    ]
    assert EnsembleDetector().analyze("Le café est fermé").damage == ()


def test_trivial_edits_do_not_swing_the_verdict():
    detector = EnsembleDetector()
    for clean in (
        "I think I am late",
        "i think i am late",
        "please read the report before we meet today. " * 40 + "\x00",
        "She waited at the door until 10 and left https://t.co/abc",
    ):
        assert not detector.predict(clean), clean
    for one, other in (
        ("xkqjvbzpwm", "xkqjvbzpwm1"),
        ("ffffffff", "ffff\u200bffff"),
        ("hgfhgf dkjfhg", "hgfhgf dkjfhg https://t.co/abc"),
    ):
        first, second = detector.score([one, other])
        assert min(first, second) >= 0.5 and abs(first - second) < 0.05


def test_fusion_reads_its_members_on_the_layers_scale():
    detector = EnsembleDetector(profile="english_fusion")
    assert detector.predict(["erpzewasysst", "llapaf"]) == [True, True]
    assert not detector.predict("Alice Nguyen and Priya Ramaswamy")


def test_a_strategy_written_elsewhere_reads_the_text_as_given():
    class Hidden(BaseStrategy):
        def _predict_proba_impl(self, text):
            return min(1.0, 0.25 * sum(text.count(c) for c in "\u200b\x00"))

    assert Hidden().predict_proba("a\u200bb\u200bcd\x00e") == 0.75


def test_a_subclass_can_still_refuse_a_text():
    class Reluctant(VowelRatioStrategy):
        def applicable(self, text):
            return "!" not in text and super().applicable(text)

    assert Reluctant().predict_proba("xkcdqz qwfpg") > 0.5
    assert Reluctant().predict_proba("xkcdqz qwfpg!") == 0.0


def test_a_damaged_passage_shows_in_a_long_text():
    detector = EnsembleDetector()
    page = "please read the report before we meet today. " * 125
    for damage in ("\ufffd" * 60, "caf\u00c3\u00a9 " * 12):
        assert detector.predict(page + damage + page)
    assert not detector.predict(page + "\ufffd" + page)


def test_a_profile_pickled_with_old_defaults_scores_like_a_new_one():
    text = "please send xqzvkjw now"
    new = EnsembleDetector(profile="llm_output")
    old = EnsembleDetector(profile="llm_output")
    for member in old._detectors:
        if hasattr(member._strategy_instance, "min_word_length"):
            member._strategy_instance.min_word_length = 8
    assert old.score(text) != new.score(text)
    assert pickle.loads(pickle.dumps(old)).score(text) == new.score(text)
