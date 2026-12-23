import re
from typing import Any, Dict, Pattern

from ...data import ENGLISH_WORDS
from ...validation import parameter_value
from .base import BaseStrategy, Kind

# Laughter written out: "hahaha", "hehehe", "ahahah", "jajaja", "lololol".
_LAUGHTER = re.compile(
    r"(?:[hj][aeiou]){2,}[hj]?|(?:[aeiou]h){2,}[aeiou]?|(?:lo){2,}l?"
)
_RUN = re.compile(r"([a-z])\1{2,}")


def _strip_edges(token: str) -> str:
    """The token without the characters outside a-z at either end. Scanned
    from each end: an anchored regex is quadratic on "a1111...1a"."""
    start, end = 0, len(token)
    while start < end and not "a" <= token[start] <= "z":
        start += 1
    while end > start and not "a" <= token[end - 1] <= "z":
        end -= 1
    return token[start:end]


def without_expressive(text: str) -> str:
    """The text's whitespace-separated tokens, without expressive words."""
    return " ".join(
        token
        for token in text.split()
        if not expressive(_strip_edges(token.lower()))
    )


def expressive(word: str) -> bool:
    """Laughter, or an English word with a letter held ("sooooo",
    "yesss", "goooood"): emphasis in chat, not garble."""
    if _LAUGHTER.fullmatch(word):
        return True
    if not _RUN.search(word):
        return False
    return any(
        _RUN.sub(lambda m: m.group(1) * width, word) in ENGLISH_WORDS
        for width in (1, 2)
    )


class PatternMatchingStrategy(BaseStrategy):
    """Regular expressions for keyboard rows, repeats and consonant runs.

    Args:
        patterns: your own expressions by name, added to the defaults. They
            may span words, digits and punctuation, so a detector given this
            option is scored on the whole text, not word by word.
        override_defaults: use only ``patterns`` (default False)
    """

    kind = Kind.PATTERN

    DEFAULT_PATTERNS: Dict[str, str] = {
        "special_chars": r"[^a-zA-Z0-9\s]{3,}",
        "repeated_chars": r"([a-zA-Z])\1{3,}",
        "uppercase_sequence": r"[A-Z]{5,}",
        "long_numbers": r"[0-9]{8,}",
        "keyboard_row_qwerty": (
            "(?i)(qwert|werty|ertyu|rtyui|tyuio|yuiop|asdfg|sdfgh|df"
            "ghj|fghjk|ghjkl|zxcvb|xcvbn|cvbnm)"
        ),
        "keyboard_row_reverse": (
            "(?i)(poiuy|oiuyt|iuytr|uytre|ytrew|trewq|lkjhg|kjhgf|jh"
            "gfd|hgfds|gfdsa|mnbvc|nbvcx|bvcxz)"
        ),
        "consonant_cluster": r"[bcdfghjklmnpqrstvwxz]{5,}",
        "alternating_pattern": r"(?i)([a-z])(?!\1)([a-z])(\1\2){2,}",
    }

    # Weak patterns match legitimate text too often (ALL-CAPS headlines,
    # order numbers, "----" rulers, "://" in URLs) to be decisive alone;
    # they only corroborate a strong match. consonant_cluster only sees
    # novel words, which drops dictionary words and short ALL-CAPS
    # acronyms (HTTPS, JSON).
    # repeated_chars is letters-only; digit runs ("10000") are covered by
    # long_numbers (weak) only.
    WEAK_PATTERNS = {"special_chars", "uppercase_sequence", "long_numbers"}

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._compiled_patterns: Dict[str, Pattern] = self._compile_patterns()
        self._read_whole_text_for_own_patterns()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._read_whole_text_for_own_patterns()

    def _read_whole_text_for_own_patterns(self) -> None:
        if self.kwargs.get("patterns"):
            self.kind = Kind.TEXT

    def _compile_patterns(self) -> Dict[str, Pattern]:
        custom_patterns = self.kwargs.get("patterns", {})
        override_defaults = parameter_value(
            "override_defaults",
            self.kwargs.get("override_defaults", False),
            False,
        )

        if override_defaults:
            patterns = custom_patterns
        else:
            patterns = {**self.DEFAULT_PATTERNS, **custom_patterns}

        compiled = {}
        for name, regex in patterns.items():
            try:
                compiled[name] = re.compile(regex)
            except re.error as error:
                raise ValueError(
                    f"invalid pattern {name!r} ({regex!r}): {error}"
                ) from error
        return compiled

    # consonant_cluster only judges words the dictionary cannot vouch for;
    # "strengths", "catchphrase" and "worthwhile" are real English.
    NOVEL_ONLY_PATTERNS = {"consonant_cluster"}
    # Laughter and held letters repeat by design; these patterns skip
    # them ("hahaha", "sooooo good") but still see "abababab", "xxxxxxx".
    EXPRESSIVE_EXEMPT_PATTERNS = {"repeated_chars", "alternating_pattern"}

    def _predict_proba_impl(self, text: str) -> float:
        if not self._compiled_patterns:
            return 0.0

        # URL/email tokens legitimately contain consonant runs ("https")
        # and symbol clusters ("://")
        text = " ".join(
            t
            for t in text.split()
            if "://" not in t
            and "@" not in t
            and not t.lower().startswith("www.")
        )
        novel_text = None
        plain_text = None

        strong = weak = 0
        for name, pattern in self._compiled_patterns.items():
            target = text
            if name in self.NOVEL_ONLY_PATTERNS:
                if novel_text is None:
                    novel_text = " ".join(self._novel_words(text))
                target = novel_text
            elif name in self.EXPRESSIVE_EXEMPT_PATTERNS:
                if plain_text is None:
                    plain_text = without_expressive(text)
                target = plain_text
            if pattern.search(target):
                if name in self.WEAK_PATTERNS:
                    weak += 1
                else:
                    strong += 1

        if strong == 0 and weak == 0:
            return 0.0
        if strong == 0:
            # Weak evidence alone never crosses the default threshold
            return min(0.3 + 0.08 * (weak - 1), 0.45)
        return min(0.65 + 0.08 * (strong - 1 + weak), 1.0)
