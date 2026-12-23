"""What the shared layer promises: the same verdict for the same text."""

from pygarble import EnsembleDetector, GarbleDetector


def test_invisible_edits_do_not_move_scores_and_spans_stay_original():
    plain = "please don't send xqzvkjw to the café today"
    edited = (
        "please don\u2019t send xq\u200bzv\u00adkjw to the cafe\u0301 today"
    )
    for detector in (EnsembleDetector(), GarbleDetector("word_anomaly")):
        assert detector.score(edited) == detector.score(plain) > 0
        (span,) = detector.analyze(edited).spans
        assert edited[span.start : span.end] == "xq\u200bzv\u00adkjw"
