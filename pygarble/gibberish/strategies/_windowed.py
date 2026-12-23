"""Shared scoring for the windowed English-reference strategies."""

import statistics
from abc import abstractmethod
from functools import lru_cache
from typing import Any, Dict

from ...validation import finite_number, positive_int
from ..analysis import Evidence
from ..measures import bucket, standardised, windows
from ..preprocessing import TextFeatures
from ..scoring import sigmoid
from .base import BaseStrategy, EvidenceStrategy, Kind  # noqa: F401


@lru_cache(maxsize=None)
def reference_text() -> str:
    """Reference words joined with the most frequent last."""
    from ...data import REFERENCE_WORDS

    return " ".join(reversed(REFERENCE_WORDS))


class WindowedStrategy(EvidenceStrategy):
    """Score a raw statistic against the synthetic English null.

    The normalised text (lowercase ASCII words, identifiers and allowlisted
    words removed) is split into windows of at most 127 characters. Each
    window's statistic is standardised against the null for its length
    bucket, and the median over windows is mapped through a sigmoid. The
    layer trusts the answer less on short text and on mostly known words.
    """

    kind = Kind.STREAM

    # Key into STATISTIC_NULL and the reason reported with the score.
    statistic: str
    reason: str

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.midpoint = finite_number("midpoint", kwargs.get("midpoint", 1.5))
        self.scale = finite_number("scale", kwargs.get("scale", 2.0))
        self.min_length = positive_int(
            "min_length", kwargs.get("min_length", 4)
        )
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Pickles from 0.12 and earlier hold the old default of 8.
        self.__dict__.update(state)
        self.min_length = state["kwargs"].get("min_length", 4)

    @abstractmethod
    def _raw(self, window: str) -> float:
        """The statistic on one window; higher is less like English."""

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        from ...data import STATISTIC_NULL

        text = " ".join(features.ascii_words)
        if len(text) < self.min_length:
            return Evidence(0.0, False, "insufficient_text")
        table = STATISTIC_NULL[self.statistic]
        z = statistics.median(
            standardised(self._raw(window), bucket(len(window)), table)
            for window in windows(text)
        )
        return Evidence(
            sigmoid(self.scale * (z - self.midpoint)), True, self.reason
        )
