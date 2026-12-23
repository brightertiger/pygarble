"""English-versus-uniform bigram likelihood ratio (a heuristic score)."""

import math
from typing import Any

from ..._compat import forward_removed
from ...validation import finite_number, positive_int
from ..analysis import Evidence
from ..preprocessing import TextFeatures
from ..scoring import sigmoid
from .base import BaseStrategy, EvidenceStrategy, Kind  # noqa: F401


class LogLikelihoodRatioStrategy(EvidenceStrategy):
    """English-versus-uniform bigram likelihood ratio (a heuristic score).

    Args:
        llr_midpoint: average log-ratio per letter pair at which a word
            scores 0.5 (default -1.0)
        llr_scale: sigmoid steepness, positive (default 1.5)
        min_bigrams: fewest letter pairs judged (default 3)
        skip_known_words: accepted for compatibility and without effect;
            known words never carry evidence
    """

    kind = Kind.FIT

    # Class default keeps pickles from earlier releases loadable.
    skip_known_words = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        skip = kwargs.get("skip_known_words", False)
        if not isinstance(skip, bool):
            raise TypeError("skip_known_words must be a bool")
        self.skip_known_words = skip
        self.llr_midpoint = finite_number(
            "llr_midpoint", kwargs.get("llr_midpoint", -1.0)
        )
        self.llr_scale = finite_number(
            "llr_scale", kwargs.get("llr_scale", 1.5)
        )
        self.min_bigrams = positive_int(
            "min_bigrams", kwargs.get("min_bigrams", 3)
        )
        if self.llr_scale <= 0:
            raise ValueError("llr_scale must be positive")

    def _average_llr(self, text: str) -> float:
        total, count = TextFeatures(text).bigram_stats
        return (
            total / count + math.log(27.0)
            if count >= self.min_bigrams
            else 0.0
        )

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        total, count = features.bigram_stats
        if count < self.min_bigrams:
            return Evidence(0.0, False, "insufficient_bigrams")
        mean = total / count + math.log(27.0)
        return Evidence(
            sigmoid(self.llr_scale * (self.llr_midpoint - mean)),
            True,
            "english_uniform_likelihood_ratio",
        )


# Names this module exported in 0.8.0.
_MOVED = {
    "BIGRAM_LOG_PROBS": "pygarble.data",
    "DEFAULT_LOG_PROB": "pygarble.data",
}


def __getattr__(name: str) -> Any:
    return forward_removed(
        "pygarble.strategies.log_likelihood_ratio", name, _MOVED
    )
