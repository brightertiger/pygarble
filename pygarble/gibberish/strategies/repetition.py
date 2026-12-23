"""
Repetition detection strategy for garble detection.

Detects text with excessive character or pattern repetition.
"""

import re
import unicodedata
from collections import Counter
from typing import Any, List

from ...validation import parameter_value
from .base import BaseStrategy, Kind
from .pattern_matching import without_expressive

# Structured tokens whose repeated groups are format, not garble: a MAC
# address is six groups of two hex digits joined by ":" or "-"; clock
# times, timecodes and IPv6 addresses are three to eight groups of one to
# four hex digits joined by ":" ("00:00:00:00"). They are blanked before
# the repetition checks; a longer chain ("ab:ab:ab:..." x 14) is not.
_STRUCTURED = re.compile(
    r"(?<![\w:\-])(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){2,7}"
    r"|[0-9a-f]{2}(?:-[0-9a-f]{2}){5})(?![\w:\-])"
)
# Short digit repetition is ordinary ("Scores: 1, 1, 1, 2", "| 0 | 0 |"),
# but a long loop of a digit-only unit is degenerate output: ten or more
# repeats of a unit with a separator ("0 0 0 ...", "1, 1, 1, ..."), or
# twenty or more without one ("1111..."), so that IDs and round amounts
# up to nineteen digits stay clean.
_DIGIT_LOOP = re.compile(r"(\d{1,3}[^\w\n]{1,2})\1{9,}|(\d{1,3})\2{19,}")


class RepetitionStrategy(BaseStrategy):
    """
    Detect garbled text based on character/pattern repetition.

    This strategy identifies:
    - Repeated single characters (aaaaaaa)
    - Repeated bigrams (ababababab)
    - Repeated trigrams (abcabcabc)
    - Repeated words (test test test)
    - Low character diversity

    Parameters
    ----------
    max_char_repeat : int, optional
        Maximum allowed consecutive repeated characters. Default is 3.

    max_pattern_repeat : int, optional
        How many consecutive occurrences of a pattern are tolerated.
        A two-character pattern counts as repetition above this number, a
        three-character pattern on reaching it (never on fewer than two
        occurrences). Default is 3, so "abababab" (four) and "abcabcabc"
        (three) count and "ababab" (three) does not.

    diversity_threshold : float, optional
        Minimum ratio of unique characters to total. Default is 0.3.

    Examples
    --------
    >>> from pygarble import GarbleDetector, Strategy
    >>> detector = GarbleDetector(Strategy.REPETITION)
    >>> detector.predict("aaaaaaaaaa")
    True
    >>> detector.predict("abababababab")
    True
    >>> detector.predict("hello world")
    False
    """

    kind = Kind.TEXT

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.max_char_repeat: int = parameter_value(
            "max_char_repeat", kwargs.get("max_char_repeat", 3), 3
        )
        self.max_pattern_repeat: int = parameter_value(
            "max_pattern_repeat", kwargs.get("max_pattern_repeat", 3), 3
        )
        self.diversity_threshold: float = parameter_value(
            "diversity_threshold", kwargs.get("diversity_threshold", 0.3), 0.3
        )

        if not 0.0 <= self.diversity_threshold <= 1.0:
            raise ValueError("diversity_threshold must be between 0.0 and 1.0")

        # Compile patterns for efficiency.
        # Only letters count as character repetition: whitespace runs and
        # formatting characters (----, ====, ....) are normal in real
        # documents, and digit runs (order numbers, round amounts) are
        # never repetition evidence.
        self._repeated_char_pattern = re.compile(
            r"([a-z])\1{" + str(self.max_char_repeat) + r",}"
        )
        self._repeated_bigram_pattern = re.compile(
            r"(?!\d{2})(.{2})\1{" + str(self.max_pattern_repeat) + r",}"
        )
        # At least one repeat: "{0,}" would match any three characters
        self._repeated_trigram_pattern = re.compile(
            r"(?!\d{3})(.{3})\1{"
            + str(max(1, self.max_pattern_repeat - 1))
            + r",}"
        )
        self._word_pattern = re.compile(r"[^\W_]+")

    def _words(self, text: str) -> List[str]:
        """Words in any script. An unspaced CJK run is one word together
        with the Latin letters inside it ("Python很好"), so a brand name in
        a Chinese sentence is not read as that word repeated. Combining
        marks are not ``\\w`` but belong to their word (Hindi vowel signs).
        """
        text = text.lower()
        if not text.isascii():
            text = "".join(
                c if c.isalnum() or unicodedata.category(c)[0] == "M" else " "
                for c in text
            )
            return text.split()
        return self._word_pattern.findall(text)

    def _check_char_repetition(self, text: str) -> float:
        """Check for repeated single characters. A held letter in an
        English word ("sooooo good") is emphasis, not repetition."""
        text = without_expressive(text)
        matches = self._repeated_char_pattern.findall(text.lower())
        if matches:
            # Find longest repetition
            all_matches = self._repeated_char_pattern.finditer(text.lower())
            max_len = max(len(m.group(0)) for m in all_matches)
            # Score based on length of repetition
            return min(1.0, max_len / 10.0)
        return 0.0

    def _check_pattern_repetition(self, text: str) -> float:
        """Check for repeated bigram/trigram patterns."""
        text_lower = text.lower()
        score = 0.0

        # Check bigram repetition (repeating unit must contain something
        # a letter; repeated digits, whitespace or formatting such as
        # "1, 1, 1" or "| 0 | 0 |" is not garble)
        bigram_matches = [
            m
            for m in self._repeated_bigram_pattern.finditer(text_lower)
            if any(ch.isalpha() for ch in m.group(1))
        ]
        if bigram_matches:
            max_len = max(len(m.group(0)) for m in bigram_matches)
            score = max(score, min(1.0, max_len / 12.0))

        # Check trigram repetition
        trigram_matches = [
            m
            for m in self._repeated_trigram_pattern.finditer(text_lower)
            if any(ch.isalpha() for ch in m.group(1))
        ]
        if trigram_matches:
            max_len = max(len(m.group(0)) for m in trigram_matches)
            score = max(score, min(1.0, max_len / 15.0))

        # Digit-only units count again once the loop is long
        loops = [len(m.group(0)) for m in _DIGIT_LOOP.finditer(text_lower)]
        if loops:
            score = max(score, min(1.0, max(loops) / 15.0))

        return score

    def _check_word_repetition(self, text: str) -> float:
        """
        Check for repeated words (test test test) or repeated
        two-word cycles (foo bar foo bar foo bar).
        """
        words = self._words(text)
        if len(words) < 3:
            return 0.0

        # A single token dominating the text: either the whole text is one
        # repeated word ("test test test") or, with five or more words, the
        # top token holds at least 60% ("no no no no yes"). Three- and
        # four-word emphasis ("very very very good") is ordinary English.
        # Only a word with a letter is repetition evidence: "1, 1, 1, 2".
        counts = Counter(w for w in words if not w.isdigit())
        top_count = max(counts.values()) if counts else 0
        top_ratio = top_count / len(words)
        if top_count >= 3 and (
            top_count == len(words) or (len(words) >= 5 and top_ratio >= 0.6)
        ):
            return min(1.0, top_ratio)

        # Repeated two-word cycle (needs at least 2 full cycles + 1 word)
        if not counts:
            return 0.0
        if len(words) >= 5 and words[0] != words[1]:
            if all(w == words[i % 2] for i, w in enumerate(words)):
                return 0.8

        # A fixed period bound keeps incomplete-cycle detection linear.
        for period in range(3, min(8, len(words) // 3) + 1):
            if all(word == words[i % period] for i, word in enumerate(words)):
                return 0.8
        return 0.0

    def _check_diversity(self, text: str) -> float:
        """
        Check character diversity.

        Low diversity (few unique characters) suggests garbled text.
        """
        # Only letters count: digits are never repetition evidence, and a
        # table of zeros is not garble.
        chars = [c.lower() for c in text if c.isalpha()]

        if len(chars) < 4:
            return 0.0

        unique_chars = len(set(chars))

        # There are only ~36 possible alphanumeric characters, so raw
        # unique/total shrinks with length for perfectly normal text.
        # Compare against the best diversity achievable at this length
        # so long paragraphs are judged fairly.
        max_possible = min(len(chars), 36)
        diversity = unique_chars / max_possible

        if diversity >= self.diversity_threshold:
            return 0.0
        else:
            # Low diversity = high garble score
            return 1.0 - (diversity / self.diversity_threshold)

    def _predict_proba_impl(self, text: str) -> float:
        """
        Compute garble probability based on repetition analysis.

        Combines multiple repetition signals.
        """
        if not text or len(text) < 3:
            return 0.0

        text = _STRUCTURED.sub(" ", text.lower())

        # Calculate individual scores
        char_rep_score = self._check_char_repetition(text)
        pattern_rep_score = self._check_pattern_repetition(text)
        diversity_score = self._check_diversity(text)
        word_rep_score = self._check_word_repetition(text)

        # Combine scores - take maximum (any repetition type is suspicious)
        combined_score = max(
            char_rep_score, pattern_rep_score, diversity_score, word_rep_score
        )

        return min(1.0, combined_score)
