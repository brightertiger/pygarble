"""
Letter Frequency Strategy for detecting garbled text.

Detects text with letter frequency distributions that deviate extremely
from English norms. Uses a very conservative threshold to avoid false
positives from short text or specialized vocabulary.
"""

from collections import Counter
from typing import Any

from ...validation import finite_number, positive_int
from .base import BaseStrategy
from .pronounceability import has_latin, only_other_scripts


class LetterFrequencyStrategy(BaseStrategy):
    """
    Detects garbled text by comparing letter frequencies to English norms.

    English has a characteristic letter frequency distribution (ETAOIN...).
    Random gibberish typically deviates significantly from this pattern.

    Uses conservative thresholds to handle:
    - Short text (naturally noisy)
    - Technical jargon
    - Proper nouns and acronyms
    """

    # Expected letter frequencies in English (approximate percentages)
    # From large corpus analysis
    ENGLISH_FREQ = {
        "e": 12.7,
        "t": 9.1,
        "a": 8.2,
        "o": 7.5,
        "i": 7.0,
        "n": 6.7,
        "s": 6.3,
        "h": 6.1,
        "r": 6.0,
        "d": 4.3,
        "l": 4.0,
        "c": 2.8,
        "u": 2.8,
        "m": 2.4,
        "w": 2.4,
        "f": 2.2,
        "g": 2.0,
        "y": 2.0,
        "p": 1.9,
        "b": 1.5,
        "v": 1.0,
        "k": 0.8,
        "j": 0.15,
        "x": 0.15,
        "q": 0.10,
        "z": 0.07,
    }

    # Most common letters - if these are rare, text is suspicious
    TOP_LETTERS = frozenset("etaoinsr")

    # Rare letters - if these dominate, text is suspicious
    RARE_LETTERS = frozenset("jxqz")

    def __init__(
        self,
        deviation_threshold: float = 2.0,
        min_length: int = 20,
        **kwargs: Any,
    ):
        """
        Initialize the letter frequency strategy.

        Args:
            deviation_threshold: Chi-squared distance from English letter
                frequencies, divided by the number of letters, at which
                the text is flagged (default 2.0). Higher values are more
                conservative.
            min_length: Minimum text length to analyze (default 20)
        """
        super().__init__(**kwargs)
        self.deviation_threshold = finite_number(
            "deviation_threshold", deviation_threshold
        )
        if self.deviation_threshold <= 0:
            raise ValueError("deviation_threshold must be positive")
        self.min_length = positive_int("min_length", min_length)

    def applicable(self, text: str) -> bool:
        """Text written only in other scripts is no evidence either way."""
        self._validate_input(text)
        return not only_other_scripts(text)

    def _calculate_chi_squared(self, alpha_text: str) -> float:
        """Chi-squared statistic for the letters of the novel words."""
        if len(alpha_text) < self.min_length:
            return 0.0

        observed = Counter(alpha_text)
        total = len(alpha_text)

        chi_squared = 0.0
        for letter, expected_pct in self.ENGLISH_FREQ.items():
            observed_count = observed.get(letter, 0)
            expected_count = (expected_pct / 100) * total

            # Clamp tiny expected counts instead of skipping rare letters
            # (j/x/q/z): an observed surplus of rare letters in short text
            # must still register as deviation
            expected_count = max(expected_count, 0.5)
            diff = observed_count - expected_count
            chi_squared += (diff**2) / expected_count

        return chi_squared

    def _check_extreme_patterns(self, alpha_text: str) -> float:
        """Check the novel words' letters for extremely abnormal patterns."""
        if len(alpha_text) < self.min_length:
            return 0.0

        counts = Counter(alpha_text)
        total = len(alpha_text)

        # Check if rare letters dominate
        rare_count = sum(counts.get(c, 0) for c in self.RARE_LETTERS)
        rare_ratio = rare_count / total

        # Check if common letters are absent
        common_count = sum(counts.get(c, 0) for c in self.TOP_LETTERS)
        common_ratio = common_count / total

        score = 0.0

        # Rare letters normally make up ~0.5% of text
        # If > 15%, very suspicious
        if rare_ratio > 0.15:
            score += 0.4

        # Common letters normally make up ~60% of text
        # If < 30%, very suspicious
        if common_ratio < 0.30:
            score += 0.4

        # Check for single letter dominance
        if counts:
            max_freq = max(counts.values()) / total
            # Any single letter > 30% is suspicious (normal max is ~13%)
            if max_freq > 0.30:
                score += 0.3

        return min(1.0, score)

    def _predict_proba_impl(self, text: str) -> float:
        alpha_text = "".join(
            word for word in self._novel_words(text) if has_latin(word)
        )

        if len(alpha_text) < self.min_length:
            return 0.0

        # Check extreme patterns first (faster)
        extreme_score = self._check_extreme_patterns(alpha_text)
        if extreme_score >= 0.7:
            return extreme_score

        # Calculate chi-squared statistic
        chi_sq = self._calculate_chi_squared(alpha_text)

        # Normalize to per-character chi-squared for a
        # sample-size-independent measure of deviation
        normalized = chi_sq / len(alpha_text)

        # The 0.5 decision lands on the threshold
        if normalized >= self.deviation_threshold:
            return min(
                1.0, 0.5 + (normalized - self.deviation_threshold) * 0.1
            )

        return max(extreme_score, normalized / self.deviation_threshold * 0.3)
