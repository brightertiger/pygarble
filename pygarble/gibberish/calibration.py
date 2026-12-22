"""Pick a decision threshold from labeled examples."""

import math
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from ..validation import reject_string, unit_interval, validate_batch


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float


@dataclass(frozen=True)
class CalibrationReport:
    recommended: ThresholdPoint
    objective: str
    max_false_positive_rate: Optional[float]
    garbled: int
    clean: int
    points: Tuple[ThresholdPoint, ...]


def _point(
    threshold: float, garbled: Sequence[float], clean: Sequence[float]
) -> ThresholdPoint:
    """Metrics at one cut; garbled and clean must be sorted ascending."""
    tp = len(garbled) - bisect_left(garbled, threshold)
    fp = len(clean) - bisect_left(clean, threshold)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / len(garbled)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return ThresholdPoint(threshold, precision, recall, f1, fp / len(clean))


def calibrate(
    detector: Any,
    garbled: Iterable[str],
    clean: Iterable[str],
    *,
    objective: str = "f1",
    max_false_positive_rate: Optional[float] = None,
    thresholds: Optional[Iterable[float]] = None,
) -> CalibrationReport:
    """Score both samples once and sweep candidate thresholds.

    objective="f1" picks the highest F1; objective="max_fpr" picks the
    highest recall whose false-positive rate stays within
    max_false_positive_rate, which is required for and only accepted with
    that objective. If no candidate satisfies the limit, the cut 1.0 is
    recommended and recommended.false_positive_rate shows the unmet
    constraint. Ties resolve to the highest threshold.

    The sweep runs over the value ``predict`` compares with the threshold,
    so a detector rebuilt with the recommended threshold reproduces the
    reported metrics on the same texts. That value is the score, except
    under voting="majority", where it is the highest threshold that more
    than half of the applicable members reach. Texts the detector abstains
    on are never flagged, whatever the threshold. A custom detector only
    needs a ``score`` method that takes a list of texts.

    The recommended threshold is the midpoint of the gap between the chosen
    cut and the highest score below it, so it is not itself an observed
    score; `points` still lists every observed candidate. The midpoint
    applies only when the chosen cut is an observed score and candidates
    were not passed explicitly, which keeps the reported metrics exact; it
    never applies to the 1.0 fallback.
    """
    garbled_texts, clean_texts, limit = _checked(
        garbled, clean, objective, max_false_positive_rate
    )
    # Sorted once so each candidate cut is counted by bisection.
    score = getattr(detector, "_decision_scores", detector.score)
    garbled_scores: List[float] = sorted(score(garbled_texts))
    clean_scores: List[float] = sorted(score(clean_texts))
    observed = (set(garbled_scores) | set(clean_scores)) - {-math.inf}
    if thresholds is None:
        candidates = sorted(observed | {0.0, 1.0})
    else:
        candidates = sorted(
            {unit_interval("threshold", t) for t in thresholds}
        )
    points = tuple(_point(t, garbled_scores, clean_scores) for t in candidates)
    best, fallback = _choose(points, limit, garbled_scores, clean_scores)
    if thresholds is None and not fallback and best.threshold in observed:
        best = _gap_midpoint(best, candidates)
    return CalibrationReport(
        best, objective, limit, len(garbled_texts), len(clean_texts), points
    )


def _checked(
    garbled: Iterable[str],
    clean: Iterable[str],
    objective: str,
    max_false_positive_rate: Optional[float],
) -> Tuple[List[str], List[str], Optional[float]]:
    """Both samples as lists, and the false-positive limit (max_fpr only)."""
    reject_string("garbled", garbled, "texts")
    reject_string("clean", clean, "texts")
    garbled_texts = list(garbled)
    clean_texts = list(clean)
    if not garbled_texts or not clean_texts:
        raise ValueError(
            "garbled and clean must each contain at least one text"
        )
    validate_batch(garbled_texts)
    validate_batch(clean_texts)
    if objective not in ("f1", "max_fpr"):
        raise ValueError("objective must be 'f1' or 'max_fpr'")
    if objective == "f1" and max_false_positive_rate is not None:
        raise ValueError(
            "max_false_positive_rate requires objective='max_fpr'"
        )
    limit: Optional[float] = None
    if objective == "max_fpr":
        if max_false_positive_rate is None:
            raise ValueError(
                "max_false_positive_rate is required for objective='max_fpr'"
            )
        limit = unit_interval(
            "max_false_positive_rate", max_false_positive_rate
        )
    return garbled_texts, clean_texts, limit


def _choose(
    points: Sequence[ThresholdPoint],
    limit: Optional[float],
    garbled_scores: Sequence[float],
    clean_scores: Sequence[float],
) -> Tuple[ThresholdPoint, bool]:
    """The best point (highest F1, or highest recall within the limit),
    and whether no point met the limit so the cut 1.0 stands in."""
    if limit is None:
        return max(points, key=lambda p: (p.f1, p.threshold)), False
    eligible = [p for p in points if p.false_positive_rate <= limit]
    if eligible:
        return max(eligible, key=lambda p: (p.recall, p.threshold)), False
    return _point(1.0, garbled_scores, clean_scores), True


def _gap_midpoint(
    best: ThresholdPoint, candidates: Sequence[float]
) -> ThresholdPoint:
    below = [t for t in candidates if t < best.threshold]
    if not below:
        return best
    # No observed score lies strictly inside the gap, so every metric of
    # the chosen cut holds at the midpoint too, unless the two scores are
    # neighbouring floats and the midpoint rounds down to the lower one.
    midpoint = (max(below) + best.threshold) / 2
    return replace(best, threshold=midpoint) if midpoint > max(below) else best
