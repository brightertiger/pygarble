"""
Word lookup strategy for garble detection.

Uses an embedded set of common English words to validate text.
No external dependencies required.
"""

import re
from typing import Any, List

from ...data import ENGLISH_WORDS
from ...validation import parameter_value
from ..preprocessing import APOSTROPHES
from .base import BaseStrategy, Kind

# A word with its contraction endings ("we've", "couldn't've"), or an ending
# whose word is missing because the allowlist blanked it.
_ENDING = r"'(?:t|s|d|m|ll|re|ve)\b"
_WORD = re.compile(
    rf"([a-z]+)((?:{_ENDING})*)|{_ENDING}",
    re.IGNORECASE,
)
# One-letter English words; the dictionary starts at two letters.
_ONE_LETTER_WORDS = frozenset({"a", "i"})


def _is_known(word: str) -> bool:
    lower = word.lower()
    return lower in ENGLISH_WORDS or lower in _ONE_LETTER_WORDS


class WordLookupStrategy(BaseStrategy):
    """
    Detect garbled text by checking words against a dictionary.

    The score grows with the share of the letters in words missing from
    the embedded English word set (49,330 words derived from Peter
    Norvig's word frequency list). Names, acronyms and words one edit from
    a known word count for less.

    Parameters
    ----------
    unknown_threshold : float, optional
        Share of the letters in unknown words above which text is
        considered garbled. Default is 0.5 (50% of the letters).

    min_word_length : int, optional
        Minimum word length to check. Shorter words are ignored.
        Default is 2.

    Examples
    --------
    >>> from pygarble import GarbleDetector, Strategy
    >>> detector = GarbleDetector(Strategy.WORD_LOOKUP)
    >>> detector.predict("hello world")
    False
    >>> detector.predict("xyzzy plugh frobnitz")
    True
    """

    kind = Kind.SHARE

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.unknown_threshold: float = parameter_value(
            "unknown_threshold", kwargs.get("unknown_threshold", 0.5), 0.5
        )
        self.min_word_length: int = parameter_value(
            "min_word_length", kwargs.get("min_word_length", 2), 2
        )

        if not 0.0 <= self.unknown_threshold <= 1.0:
            raise ValueError("unknown_threshold must be between 0.0 and 1.0")
        if self.min_word_length < 1:
            raise ValueError("min_word_length must be at least 1")

    def _normalize(self, text: str) -> str:
        # Apostrophes first: folding turns the acute accent into a space.
        return self._fold_diacritics(text.translate(APOSTROPHES))

    def _tokenize(self, text: str) -> List[str]:
        """Extract words from text, preserving case.

        Diacritics are folded first so accented words (café) match
        their ASCII dictionary entries (cafe) instead of being split
        at the accent. A contraction or possessive gives one word, the
        one it is built on (we've -> we, couldn't -> could).
        """
        words = []
        for match in _WORD.finditer(self._normalize(text)):
            word, endings = match.group(1), match.group(2)
            if not word or len(word) < self.min_word_length:
                continue
            # "don" and "won" are entries themselves; "couldn" is not.
            if (
                endings[1:2] in ("t", "T")
                and word[-1] in "nN"
                and not _is_known(word)
                and _is_known(word[:-1])
            ):
                word = word[:-1]
            words.append(word)
        return words

    def _share(self) -> float:
        # The layer flags text whose odd letters pass this share.
        return self.unknown_threshold

    def _judges(self, text: str) -> bool:
        """Abstain on texts with no Latin-letter word. Words below
        min_word_length are not looked up but still count here."""
        return any(
            match.group(1) for match in _WORD.finditer(self._normalize(text))
        )

    def _compute_unknown_ratio(self, text: str) -> float:
        """
        Compute the (weighted) ratio of words not found in the dictionary.

        Unknown Titlecase words are likely proper nouns (names, brands,
        places) rather than gibberish, so they count at half weight.

        Returns a value between 0 and 1 where higher means more
        unknown words (more likely garbled).
        """
        words = self._tokenize(text)

        if not words:
            return 0.0  # No words to check

        unknown_weight = 0.0
        for word in words:
            if _is_known(word):
                continue
            unknown_weight += 0.5 if word.istitle() else 1.0

        return unknown_weight / len(words)

    def _predict_proba_impl(self, text: str) -> float:
        """
        Compute garble probability based on word lookup.

        Returns a value between 0 and 1 where:
        - 0.0 = all words found in dictionary
        - 1.0 = all words unknown

        The default uses the raw unknown fraction. Custom thresholds map
        their configured fraction to 0.5; this is not a probability.
        """
        ratio = self._compute_unknown_ratio(text)
        # Map the configured unknown fraction to 0.5; preserve the old
        # identity mapping when unknown_threshold is the default 0.5.
        if ratio == 0.0:
            return 0.0
        if ratio >= self.unknown_threshold:
            if self.unknown_threshold == 1.0:
                return 0.5
            return 0.5 + 0.5 * (ratio - self.unknown_threshold) / (
                1.0 - self.unknown_threshold
            )
        return 0.5 * ratio / self.unknown_threshold
