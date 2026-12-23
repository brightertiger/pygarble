"""What the shared layer promises: the same verdict for the same text."""

from pygarble import EnsembleDetector, GarbleDetector


def test_invisible_edits_do_not_move_scores_and_spans_stay_original():
    plain = "please don't send xqzvkjw to the café today"
    edited = (
        "please don\u2019t send xq\u200bzv\u00adkjw to the cafe\u0301 today"
    )
    for detector in (EnsembleDetector(), GarbleDetector("word_anomaly")):
        assert detector.score(edited) == detector.score(plain) > 0
        for span in detector.analyze(edited).spans:
            assert edited[span.start : span.end] == "xq\u200bzv\u00adkjw"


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
