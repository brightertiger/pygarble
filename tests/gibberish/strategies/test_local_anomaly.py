"""LocalAnomaly: only severely unlikely words are flagged."""

from pygarble import GarbleDetector, Strategy


def test_a_severe_word_is_flagged_and_marked():
    detector = GarbleDetector(Strategy.LOCAL_ANOMALY)
    text = "please send the xqzkvbwp report today"
    result = detector.analyze(text)
    assert result.garbled is True
    (span,) = result.spans
    assert text[span.start : span.end] == "xqzkvbwp"
    assert detector.predict("please send the quarterly report today") is False
