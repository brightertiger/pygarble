"""Threshold calibration: exact math on stub scores, one real run."""

import random
import time

import pytest

from pygarble import (
    CalibrationReport,
    EnsembleDetector,
    ThresholdPoint,
    calibrate,
)


class Stub:
    def __init__(self, table):
        self.table = table

    def score(self, texts):
        return [self.table[t] for t in texts]


def test_f1_recommends_gap_midpoint():
    stub = Stub({"g1": 0.9, "g2": 0.7, "c1": 0.6, "c2": 0.1})
    report = calibrate(stub, ["g1", "g2"], ["c1", "c2"])
    assert isinstance(report, CalibrationReport)
    assert report.objective == "f1"
    assert report.garbled == 2 and report.clean == 2
    assert report.recommended.threshold == pytest.approx(0.65)
    assert report.recommended.f1 == pytest.approx(1.0)
    assert report.recommended.false_positive_rate == 0.0
    assert [p.threshold for p in report.points] == pytest.approx(
        [0.0, 0.1, 0.6, 0.7, 0.9, 1.0]
    )


def test_point_math():
    stub = Stub({"g": 0.8, "c": 0.8})
    report = calibrate(stub, ["g"], ["c"], thresholds=[0.5, 0.9])
    low, high = report.points
    assert isinstance(low, ThresholdPoint)
    assert low.precision == pytest.approx(0.5)
    assert low.recall == 1.0 and low.false_positive_rate == 1.0
    assert high.precision == 1.0  # nothing flagged: precision defined as 1
    assert high.recall == 0.0 and high.f1 == 0.0


def test_max_fpr_objective_and_fallback():
    stub = Stub({"g1": 0.9, "g2": 0.4, "c1": 0.5, "c2": 0.1})
    report = calibrate(
        stub,
        ["g1", "g2"],
        ["c1", "c2"],
        objective="max_fpr",
        max_false_positive_rate=0.0,
    )
    assert report.recommended.threshold == pytest.approx(0.7)
    assert report.recommended.recall == pytest.approx(0.5)
    strict = calibrate(
        Stub({"g": 0.3, "c": 0.9}),
        ["g"],
        ["c"],
        objective="max_fpr",
        max_false_positive_rate=0.0,
    )
    assert strict.recommended.threshold == 1.0


def test_identical_scores_do_not_divide_by_zero():
    report = calibrate(Stub({"g": 0.0, "c": 0.0}), ["g"], ["c"])
    assert report.recommended.threshold in (0.0, 1.0)
    assert 0.0 <= report.recommended.f1 <= 1.0


@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(garbled=[], clean=["a"]), ValueError),
        (dict(garbled=["a"], clean=[]), ValueError),
        (dict(garbled=["a"], clean=["b"], objective="nope"), ValueError),
        (dict(garbled=["a"], clean=["b"], objective="max_fpr"), ValueError),
        (dict(garbled=[1], clean=["b"]), TypeError),
    ],
)
def test_validation(kwargs, error):
    with pytest.raises(error):
        calibrate(EnsembleDetector(), **kwargs)


def test_real_detector_round_trip():
    garbled = ["qxzjkwpv bnmqwer", "asdfghjkl", "xkrf plmq bvzt nwsd"]
    clean = ["hello world", "the quick brown fox", "please send the invoice"]
    report = calibrate(EnsembleDetector(), garbled, clean)
    assert report.recommended.recall == 1.0
    assert report.recommended.false_positive_rate == 0.0
    assert report.recommended.threshold < 1.0
    detector = EnsembleDetector(threshold=report.recommended.threshold)
    assert detector.predict(garbled) == [True, True, True]
    assert detector.predict(clean) == [False, False, False]


def test_max_fpr_fallback_is_not_moved_to_a_midpoint():
    # A clean text scoring exactly 1.0 makes 1.0 an observed score; the
    # unmet-constraint fallback must still recommend the 1.0 cut itself.
    report = calibrate(
        Stub({"g": 0.3, "c": 1.0}),
        ["g"],
        ["c"],
        objective="max_fpr",
        max_false_positive_rate=0.0,
    )
    assert report.recommended.threshold == 1.0
    assert report.recommended.false_positive_rate == 1.0


def test_max_false_positive_rate_rejected_under_f1():
    with pytest.raises(ValueError, match="requires objective='max_fpr'"):
        calibrate(
            Stub({"g": 0.9, "c": 0.1}),
            ["g"],
            ["c"],
            max_false_positive_rate=0.1,
        )


class _Scores:
    """Scores texts by label; rounding makes scores tie, as real ones do."""

    def __init__(self, seed, n, digits=None):
        rng = random.Random(seed)
        self.by_label = {
            label: [
                rng.random() if digits is None else round(rng.random(), digits)
                for _ in range(n)
            ]
            for label in ("g", "c")
        }

    def score(self, texts):
        return list(self.by_label[texts[0]])


def _reference_points(garbled, clean, candidates):
    """The pre-fix O(N^2) sweep, kept verbatim as the oracle."""
    points = []
    for t in candidates:
        tp = sum(1 for s in garbled if s >= t)
        fp = sum(1 for s in clean if s >= t)
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / len(garbled)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        points.append(
            ThresholdPoint(t, precision, recall, f1, fp / len(clean))
        )
    return tuple(points)


def test_calibrate_matches_reference_sweep_and_scales():
    # F2: identical points at full repr on 2000+2000 texts, and fast at 20k.
    detector = _Scores(1, 2000, digits=3)
    garbled_scores = detector.by_label["g"]
    clean_scores = detector.by_label["c"]
    report = calibrate(detector, ["g"] * 2000, ["c"] * 2000)
    candidates = sorted(set(garbled_scores) | set(clean_scores) | {0.0, 1.0})
    expected = _reference_points(garbled_scores, clean_scores, candidates)
    assert repr(report.points) == repr(expected)
    start = time.perf_counter()
    calibrate(_Scores(3, 20000), ["g"] * 20000, ["c"] * 20000)
    # Distinct scores: the quadratic sweep took about 30 s here.
    assert time.perf_counter() - start < 5.0
