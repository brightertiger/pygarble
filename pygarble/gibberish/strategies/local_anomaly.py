"""Severely unlikely words: a stricter bar than word_anomaly's."""

from typing import Any

from ...validation import finite_number, positive_int
from ..analysis import Evidence
from ..preprocessing import TextFeatures
from ..scoring import word_log_probability
from .base import BaseStrategy, EvidenceStrategy, Kind  # noqa: F401


class LocalAnomalyStrategy(EvidenceStrategy):
    """Severe corruption inside otherwise normal English prose.

    Args:
        word_log_prob_threshold: average per-bigram log-probability below
            which a word is severely unlikely (default -5.5)
        min_word_length: shortest word judged (default 4; shorter words
            have too few bigrams)
        window_words: accepted for compatibility and without effect; the
            shared evidence layer weighs every bad word instead
    """

    kind = Kind.PATTERN

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.min_word_length = positive_int(
            "min_word_length", kwargs.get("min_word_length", 4)
        )
        self.word_log_prob_threshold = finite_number(
            "word_log_prob_threshold",
            kwargs.get("word_log_prob_threshold", -5.5),
        )
        self.window_words = positive_int(
            "window_words", kwargs.get("window_words", 4)
        )
        if self.window_words > 32:
            raise ValueError("window_words must be at most 32")
        if self.word_log_prob_threshold >= 0:
            raise ValueError("word_log_prob_threshold must be negative")

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        words = [
            token
            for token in features.tokens
            if token.folded.isascii()
            and len(token.folded) >= self.min_word_length
        ]
        # Only words the dictionary cannot vouch for can be anomalous.
        bad = any(
            token in features.novel
            and word_log_probability(token.folded)
            < self.word_log_prob_threshold
            for token in words
        )
        return Evidence(0.8 if bad else 0.0, bool(words), "severe_anomaly")
