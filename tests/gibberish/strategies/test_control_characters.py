from pygarble import GarbleDetector


def test_control_characters_flags_text_made_only_of_controls():
    # F8: VT, FF, U+001C-U+001F and NEL count as whitespace for str.strip().
    detector = GarbleDetector("control_characters")
    for text in ("\x1c\x1d\x1e\x1f", "\x85\x85", "\x0b\x0c"):
        analysis = detector.analyze(text)
        assert analysis.garbled and analysis.status == "garbled", repr(text)
    assert detector.analyze("  \t ").status == "insufficient_evidence"
