"""
Mojibake detection strategy for garble detection.

Detects encoding corruption patterns (UTF-8 decoded as Latin-1, etc.).
"""

import unicodedata
from dataclasses import replace
from typing import Any, List, Set, Tuple

from ...validation import parameter_value
from ..analysis import Evidence, Span
from ..pieces import damage_score
from ..preprocessing import TextFeatures
from .base import BaseStrategy, Kind

# Common mojibake byte patterns: (corrupted bytes, description)
# These occur when UTF-8 is incorrectly decoded as Latin-1 or Windows-1252
MOJIBAKE_BYTE_PATTERNS: List[Tuple[bytes, str]] = [
    # UTF-8 decoded as Latin-1 (accented characters)
    (b"\xc3\xa1", "a-acute"),
    (b"\xc3\xa9", "e-acute"),
    (b"\xc3\xad", "i-acute"),
    (b"\xc3\xb3", "o-acute"),
    (b"\xc3\xba", "u-acute"),
    (b"\xc3\xb1", "n-tilde"),
    (b"\xc3\xbc", "u-umlaut"),
    (b"\xc3\xb6", "o-umlaut"),
    (b"\xc3\xa4", "a-umlaut"),
    (b"\xc3\xa7", "c-cedilla"),
    # Common pattern starters
    (b"\xc3\x82", "A-circumflex"),
    (b"\xc3\x83", "A-tilde"),
    (b"\xc2\xa0", "nbsp"),
    # Smart quote mojibake
    (b"\xe2\x80\x99", "right-single-quote"),
    (b"\xe2\x80\x9c", "left-double-quote"),
    (b"\xe2\x80\x9d", "right-double-quote"),
    (b"\xe2\x80\x94", "em-dash"),
    (b"\xe2\x80\x93", "en-dash"),
]

# The first two of an emoji's four UTF-8 bytes, F0 9F, as cp1252.
_EMOJI_START = "\xf0\u0178"

# Common double-encoding signatures (latin-1 and cp1252 forms)
_DOUBLE_ENCODING_SIGNATURES = (
    "\xc3\x83\xc2",  # Double-encoded UTF-8 start (latin-1)
    "\xc3\x82\xc2",  # Another double-encoding pattern (latin-1)
    "\xc3ƒ\xc2",  # "ÃƒÂ" - cp1252 double-encoding
    "\xc3‚\xc2",  # "Ã‚Â" - cp1252 double-encoding
)


class MojibakeStrategy(BaseStrategy):
    """
    Detect garbled text caused by encoding corruption (mojibake).

    Mojibake occurs when text is decoded with the wrong encoding,
    producing garbled characters. This commonly happens when UTF-8
    text is decoded as Latin-1 or Windows-1252.

    This strategy detects common mojibake patterns without
    requiring external dependencies.

    Parameters
    ----------
    pattern_threshold : int, optional
        Number of mojibake patterns found to flag as garbled.
        Default is 1 (any mojibake pattern triggers detection).

    ratio_threshold : float, optional
        Density of mojibake lead/tail sequences (per character) at or
        above which density evidence is reported; the score is
        density * 5, so 0.1 maps to 0.5. Default is 0.05.

    check_replacement_char : bool, optional
        Whether to check for Unicode replacement character.
        Default is True.

    by_amount : bool, optional
        Grade by how many characters are damaged instead of whether a
        pattern is present; the two thresholds then have no effect.
        Default is False. The English profiles set it, so one stray
        character is reported but does not decide.

    Examples
    --------
    >>> from pygarble import GarbleDetector, Strategy
    >>> detector = GarbleDetector(Strategy.MOJIBAKE)
    >>> # Text with mojibake (UTF-8 bytes interpreted as Latin-1)
    >>> detector.predict_proba("hello") < 0.5  # Clean text
    True
    """

    kind = Kind.RAW
    # Class default keeps pickles from earlier releases loadable.
    by_amount = False

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.pattern_threshold: int = parameter_value(
            "pattern_threshold", kwargs.get("pattern_threshold", 1), 1
        )
        self.ratio_threshold: float = parameter_value(
            "ratio_threshold", kwargs.get("ratio_threshold", 0.05), 0.05
        )
        self.check_replacement_char: bool = parameter_value(
            "check_replacement_char",
            kwargs.get("check_replacement_char", True),
            True,
        )

        self.by_amount = parameter_value(
            "by_amount", kwargs.get("by_amount", False), False
        )

        if self.pattern_threshold < 1:
            raise ValueError("pattern_threshold must be at least 1")
        if not 0.0 <= self.ratio_threshold <= 1.0:
            raise ValueError("ratio_threshold must be between 0.0 and 1.0")

        # Convert byte patterns to string patterns for matching.
        # Real-world mojibake usually comes from misdecoding as cp1252
        # Keep both cp1252 characters and Latin-1 variants
        # (C1 controls) too since both appear in the wild.
        self._mojibake_patterns: List[str] = []
        for pattern_bytes, _ in MOJIBAKE_BYTE_PATTERNS:
            for encoding in ("cp1252", "latin-1"):
                try:
                    decoded = pattern_bytes.decode(encoding)
                except UnicodeDecodeError:
                    continue
                if decoded not in self._mojibake_patterns:
                    self._mojibake_patterns.append(decoded)

        self._replacement_char = "\ufffd"  # Unicode replacement character

        # Lead characters of typical mojibake sequences (UTF-8 lead
        # bytes 0xC2/0xC3/0xD0/0xD1/0xE2 misdecoded as single chars)
        self._mojibake_lead_chars = frozenset("\xc2\xc3\xd0\xd1\xe2")

    def _count_mojibake_patterns(self, text: str) -> int:
        """Count occurrences of known mojibake patterns."""
        count = 0
        for pattern in self._mojibake_patterns:
            count += text.count(pattern)
        return count

    def _count_replacement_chars(self, text: str) -> int:
        """Count Unicode replacement characters."""
        return text.count(self._replacement_char)

    def _is_mojibake_follow_char(self, char: str) -> bool:
        """Check if a character can be the tail of a mojibake sequence."""
        code = ord(char)
        if 0x80 <= code <= 0xFF:
            return True
        # cp1252-misdecoded continuation bytes surface as punctuation
        # and symbol characters (e.g. "€", "™", "œ" in "â€™").
        if code > 0xFF:
            category = unicodedata.category(char)
            return category.startswith("P") or category.startswith("S")
        return False

    def _high_byte_density(self, text: str) -> float:
        """
        Check for high density of mojibake-shaped character sequences.

        Standalone accented letters ("café", "naïve") are legitimate.
        Only count high-byte characters that appear in mojibake-shaped
        sequences: a lead char (Ã/Â/â/Ð/Ñ) followed by another
        high-byte, C1-control, or punctuation/symbol character - plus
        bare C1 control characters, which never occur in clean text.
        """
        if not text:
            return 0.0

        suspicious_count = 0
        for i, char in enumerate(text):
            code = ord(char)
            # C1 controls are suspicious on their own
            if 0x80 <= code <= 0x9F:
                suspicious_count += 1
                continue
            if char in self._mojibake_lead_chars and i + 1 < len(text):
                if self._is_mojibake_follow_char(text[i + 1]):
                    # Count the lead and its follower
                    suspicious_count += 2

        suspicious_count = min(suspicious_count, len(text))
        return suspicious_count / len(text)

    _has_high_byte_density = _high_byte_density

    def _check_double_encoding(self, text: str) -> bool:
        """
        Check for signs of double UTF-8 encoding.

        Double encoding produces patterns like "Ã�Â" which are
        very distinctive mojibake signatures.
        """
        return any(sig in text for sig in _DOUBLE_ENCODING_SIGNATURES)

    def _damaged(self, text: str) -> Set[int]:
        """Positions _high_byte_density counts, each of them once, and
        the start of an emoji read as cp1252, which it does not know."""
        damaged: Set[int] = set()
        for i, char in enumerate(text):
            if 0x80 <= ord(char) <= 0x9F:
                damaged.add(i)
            elif (
                char in self._mojibake_lead_chars
                and i + 1 < len(text)
                and self._is_mojibake_follow_char(text[i + 1])
            ):
                damaged.update((i, i + 1))
            elif text.startswith(_EMOJI_START, i):
                damaged.update((i, i + 1))
        return damaged

    def _damage_spans(self, text: str, damaged: Set[int]) -> Tuple[Span, ...]:
        """Where the evidence is, neighbouring characters joined."""
        damaged = set(damaged)
        for known in (*self._mojibake_patterns, *_DOUBLE_ENCODING_SIGNATURES):
            at = text.find(known)
            while at >= 0:
                damaged.update(range(at, at + len(known)))
                at = text.find(known, at + 1)
        starts = sorted(i for i in damaged if i - 1 not in damaged)
        ends = sorted(i + 1 for i in damaged if i + 1 not in damaged)
        spans = [
            Span(start, end, "mojibake_sequence")
            for start, end in zip(starts, ends)
        ]
        if self.check_replacement_char:
            # The reason control_characters gives the same character.
            spans.extend(
                Span(i, i + 1, "control_or_decoding_artifact")
                for i, char in enumerate(text)
                if char == self._replacement_char
            )
        return tuple(sorted(spans, key=lambda span: span.start))

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = self._subject(features)
        if text.isascii() and text.strip():
            return Evidence(0.0)
        result = super()._evaluate_features(features)
        if not (result.score or self.by_amount):
            return result
        damaged = self._damaged(text)
        if self.by_amount:
            places = list(damaged)
            if self.check_replacement_char:
                places += [
                    i
                    for i, char in enumerate(text)
                    if char == self._replacement_char
                ]
            score = damage_score(sorted(places), features)
            result = replace(result, score=score)
        return replace(result, spans=self._damage_spans(text, damaged))

    def _predict_proba_impl(self, text: str) -> float:
        """Compute garble probability based on mojibake detection."""
        scores = []

        # U+FFFD is unambiguous at any length.
        if self.check_replacement_char:
            replacement_count = self._count_replacement_chars(text)
            if replacement_count > 0:
                scores.append(min(1.0, 0.8 + replacement_count * 0.05))

        if len(text) >= 3:
            pattern_count = self._count_mojibake_patterns(text)
            if pattern_count >= self.pattern_threshold:
                scores.append(min(1.0, 0.7 + pattern_count * 0.1))

            byte_density = self._high_byte_density(text)
            if byte_density >= self.ratio_threshold:
                scores.append(min(1.0, byte_density * 5))

            if self._check_double_encoding(text):
                scores.append(0.95)

        return max(scores) if scores else 0.0
