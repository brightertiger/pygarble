import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import replace
from enum import Enum
from typing import Any, Dict

from ..._compat import forward_removed
from ...validation import finite_number, positive_int
from ..analysis import MODEL_VERSION, Evidence, Span
from ..options import validate_options
from ..preprocessing import TextFeatures, fold_diacritics

# Pre-compiled regex for performance
_WHITESPACE_PATTERN = re.compile(r"\s")

# Long single tokens with these prefixes are common in real data (links,
# data URIs) and should not be auto-flagged by the long-string rule.
_URL_PREFIXES = ("http://", "https://", "ftp://", "file://", "data:", "www.")


class Kind(Enum):
    """What a strategy is asked about."""

    TEXT = "text"  # the canonical text (TextFeatures.canonical)
    RAW = "raw"  # the text as given, for evidence canonical text drops


class BaseStrategy(ABC):
    kind: Kind = Kind.TEXT
    # Strategies whose allowlisted letters can only lower their score read
    # the raw text instead of the allowlist-scrubbed text.
    scrub_allowlist: bool = True
    # Strategies built on English letter statistics abstain on text written
    # only in other scripts: it is no evidence either way.
    needs_latin: bool = False

    def __init__(self, **kwargs: Any):
        self.kwargs: Dict[str, Any] = kwargs
        validate_options(type(self).__name__, kwargs)
        for name, value in kwargs.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                finite_number(name, value)
        if "max_string_length" in kwargs:
            positive_int("max_string_length", kwargs["max_string_length"])

    def predict(self, text: str) -> bool:
        return self.predict_proba(text) >= 0.5

    def model_version(self) -> str:
        """What Analysis.model_version reports for this strategy: the
        statistical contract, or a learned strategy's own model."""
        return MODEL_VERSION

    def predict_proba(self, text: str) -> float:
        self._validate_input(text)
        return self.evaluate(TextFeatures(text)).score

    def applicable(self, text: str) -> bool:
        """Whether this strategy can render a meaningful judgment on text.

        Strategies that need a minimum amount of text (e.g. word-level
        statistics) override this. EnsembleDetector only counts votes from
        applicable strategies.
        """
        if self.needs_latin:
            self._validate_input(text)
            return not TextFeatures(text).only_other_scripts
        return True

    @staticmethod
    def _validate_input(text: Any) -> None:
        if not isinstance(text, str):
            raise TypeError(
                f"text must be a string, got {type(text).__name__}"
            )

    def _is_extremely_long_string(self, text: str) -> bool:
        # Explicit compatibility option only. Length is not universal evidence.
        max_length = self.kwargs.get("max_string_length")
        if max_length is None:
            return False
        if len(text) <= max_length or _WHITESPACE_PATTERN.search(text):
            return False
        return not text.lower().startswith(_URL_PREFIXES)

    @staticmethod
    def _fold_diacritics(text: str) -> str:
        """Strip combining marks so ASCII n-gram models can score accented
        text (café -> cafe) instead of treating every accented n-gram as
        unseen."""
        return fold_diacritics(text)

    def _get_alpha_char_counts(self, text: str) -> Counter:
        return Counter(c for c in text.lower() if c.isalpha())

    def _novel_words(self, text: str, skip_titlecase: bool = False) -> list:
        """Lowercased alphabetic words that cannot be vouched for: not in
        the dictionary, not short acronyms, and free of digits/URL markers.

        Letter-pattern strategies (phonotactics, keyboard rows, character
        models) score only these, so real-but-rare words ("fjord",
        "rhythms"), acronyms (HTTP), and URLs don't register as gibberish
        while unknown tokens are still judged. skip_titlecase additionally
        drops likely proper nouns (Nguyen, McDonald) for strategies whose
        rules don't hold for names.
        """
        return [
            token.folded
            for token in TextFeatures(text).novel
            if not (skip_titlecase and token.text.istitle())
        ]

    def evaluate(self, features: TextFeatures) -> Evidence:
        self._validate_input(features.text)
        if not features.text.strip():
            return Evidence(0.0, False, "empty_input")
        view = features if self.kind is Kind.RAW else features.canonical
        if self._is_extremely_long_string(view.text):
            return Evidence(1.0, True, "explicit_length_policy")
        result = self._evaluate_features(view)
        score = finite_number("strategy score", result.score)
        if not 0.0 <= score <= 1.0:
            raise ValueError("strategy score must be between 0.0 and 1.0")
        if result.spans and view.origins is not None:
            result = replace(
                result,
                spans=tuple(
                    Span(*view.original_range(s.start, s.end), s.reason)
                    for s in result.spans
                ),
            )
        return result

    def _subject(self, features: TextFeatures) -> str:
        """The text this strategy judges: allowlisted words blanked out
        unless the class opts out."""
        return features.scrubbed if self.scrub_allowlist else features.text

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = self._subject(features)
        if not text.strip():
            return Evidence(0.0, False, "insufficient_evidence")
        if not self.applicable(text):
            return Evidence(0.0, False, "insufficient_evidence")
        return Evidence(self._predict_proba_impl(text))

    @abstractmethod
    def _predict_proba_impl(self, text: str) -> float:
        pass


class EvidenceStrategy(BaseStrategy):
    """Base for strategies that build their own Evidence.

    A subclass implements ``_evaluate_features`` only; the text methods
    follow from it, so they cannot disagree with the evidence.
    """

    def applicable(self, text: str) -> bool:
        # Not evaluate(): max_string_length decides a score, not whether
        # the strategy has enough text to judge.
        self._validate_input(text)
        return self._evaluate_features(TextFeatures(text)).applicable

    @abstractmethod
    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        pass

    def _predict_proba_impl(self, text: str) -> float:
        return self._evaluate_features(TextFeatures(text)).score


def __getattr__(name: str) -> Any:
    # 0.8.0 leaked unicodedata through this module's imports.
    return forward_removed(
        "pygarble.strategies.base", name, {"unicodedata": "unicodedata"}
    )
