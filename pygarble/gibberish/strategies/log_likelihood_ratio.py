"""English-versus-uniform bigram likelihood ratio (a heuristic score)."""

import math
from typing import Any

from ..._compat import forward_removed
from ...validation import finite_number, positive_int
from ..analysis import Evidence
from ..preprocessing import TextFeatures
from ..scoring import sigmoid
from .base import BaseStrategy


class LogLikelihoodRatioStrategy(BaseStrategy):
    """English-versus-uniform bigram likelihood ratio (a heuristic score).

    With ``skip_known_words=True`` a text whose every scored word (two or
    more letters) is a dictionary or allowlisted word scores 0.0, the rule
    markov_chain applies; the English profiles set it so short known words
    such as "fyi" are not flagged on character statistics alone. It is off
    by default so the strategy's standalone score and its Fisher null stay
    a pure character statistic.
    """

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

    def applicable(self, text: str) -> bool:
        self._validate_input(text)
        return TextFeatures(text).bigram_stats[1] >= self.min_bigrams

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
        if self.skip_known_words and _all_words_known(features):
            return Evidence(0.0, True, "known_words")
        mean = total / count + math.log(27.0)
        return Evidence(
            sigmoid(self.llr_scale * (self.llr_midpoint - mean)),
            True,
            "english_uniform_likelihood_ratio",
        )

    def _predict_proba_impl(self, text: str) -> float:
        return self._evaluate_features(TextFeatures(text)).score


def _all_words_known(features: TextFeatures) -> bool:
    from ...data import ENGLISH_WORDS

    words = [
        token.folded
        for token in features.tokens
        if not token.structured and token.folded not in features.allowlist
    ]
    return bool(words) and all(
        len(word) < 2 or word in ENGLISH_WORDS for word in words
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
