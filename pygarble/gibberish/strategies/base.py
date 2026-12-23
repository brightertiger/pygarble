import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import replace
from enum import Enum
from functools import lru_cache
from math import fsum
from typing import Any, Dict, List, cast

from ..._compat import forward_removed
from ...validation import finite_number, positive_int
from ..analysis import MODEL_VERSION, Evidence, Span
from ..options import validate_options
from ..pieces import CACHED_LETTERS, FLOOR, GOOD_FIT, SHARE, strongest
from ..preprocessing import (
    TextFeatures,
    after_marks,
    fold_diacritics,
    word_features,
)

# Pre-compiled regex for performance
_WHITESPACE_PATTERN = re.compile(r"\s")

# Long single tokens with these prefixes are common in real data (links,
# data URIs) and should not be auto-flagged by the long-string rule.
_URL_PREFIXES = ("http://", "https://", "ftp://", "file://", "data:", "www.")


class Kind(Enum):
    """What a strategy is asked about, and what its answer means.

    The first five are the shared evidence layer: the text is cut into
    weighted pieces (``TextFeatures.pieces``), the strategy's own rule is
    applied to words only, and one sum turns the answers into the score.
    """

    # Each word: how badly does it fit English? A good fit counts against.
    FIT = "fit"
    # Each word: does it show a pattern of garble? Silence says nothing.
    PATTERN = "pattern"
    # Each word, and the text is judged by the share of odd ones.
    SHARE = "share"
    # All doubtful words together, for rules one word is too short for.
    POOL = "pool"
    # All words in order, known ones included.
    STREAM = "stream"
    # The canonical text (TextFeatures.canonical).
    TEXT = "text"
    # The text as given, for evidence the canonical text drops.
    RAW = "raw"


_WORD_KINDS = frozenset({Kind.FIT, Kind.PATTERN, Kind.SHARE})
_LAYER_KINDS = _WORD_KINDS | {Kind.POOL, Kind.STREAM}
_WORD_CACHE = "_word_cache"


def _why(answer: Evidence) -> str:
    """The span reason for a word: the strategy's own when it has one."""
    if answer.spans:
        return answer.spans[0].reason
    default = Evidence.reason
    return "unlikely_word" if answer.reason == default else answer.reason


class BaseStrategy(ABC):
    # A strategy written outside this package reads the text as given.
    kind: Kind = Kind.RAW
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
        if self.kind in _LAYER_KINDS:
            self._validate_input(text)
            return self._layered(TextFeatures(text).canonical).applicable
        return self._judges(text)

    def _judges(self, text: str) -> bool:
        """Whether the strategy's own rule can judge this text or word."""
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
        if self._refuses(self._subject(features)):
            return Evidence(0.0, False, "insufficient_evidence")
        view = features if self.kind is Kind.RAW else features.canonical
        if self._is_extremely_long_string(view.text):
            return Evidence(1.0, True, "explicit_length_policy")
        result = (
            self._layered(view)
            if self.kind in _LAYER_KINDS
            else self._evaluate_features(view)
        )
        score = finite_number("strategy score", result.score)
        if not 0.0 <= score <= 1.0:
            raise ValueError("strategy score must be between 0.0 and 1.0")
        if result.spans and view.origins is not None:
            spans = []
            for span in result.spans:
                start, end = view.original_range(span.start, span.end)
                end = after_marks(features.text, end)
                spans.append(Span(start, end, span.reason))
            result = replace(result, spans=tuple(spans))
        return result

    def _refuses(self, text: str) -> bool:
        """Whether an ``applicable`` written outside this package rejects the
        text. The layer replaces only the built-in ones."""
        return (
            self.kind in _LAYER_KINDS
            and not type(self).applicable.__module__.startswith(__package__)
            and not self.applicable(text)
        )

    def _layered(self, view: TextFeatures) -> Evidence:
        """The strategy's answers about words, added up by the layer."""
        if not view.pieces:
            return Evidence(0.0, False, "insufficient_evidence")
        if self.kind is Kind.STREAM:
            return self._over_stream(view)
        judged = view.judged
        if not judged:
            return Evidence(0.0, self._could_judge(view), "known_words")
        gains = [0.0] * len(view.pieces)
        spans: List[Span] = []
        reason = "no_unlikely_words"
        applicable = False
        fit = GOOD_FIT if self.kind is Kind.FIT else 0.0
        floor = 0.0 if self.kind is Kind.SHARE else FLOOR
        pooled = None
        if self.kind is Kind.POOL:
            pooled = self._evaluate_features(
                TextFeatures(" ".join(piece.word for _, piece in judged))
            )
        best = 0.0
        for index, piece in judged:
            answer = pooled or self._ask(piece.word)
            applicable = applicable or answer.applicable
            degree = answer.score if answer.applicable else 0.0
            degree = (degree - floor) / (1.0 - floor)
            if degree < 0.0:
                degree *= fit
            gain = len(piece.word) * piece.weight * degree
            gains[index] = gain
            if gain > best:
                best, reason = gain, answer.reason
            if gain > 0.0 and pooled is None:
                spans.append(Span(piece.start, piece.end, _why(answer)))
        return Evidence(
            strongest(gains, view.windows, self._share()),
            applicable or self._could_judge(view),
            reason,
            tuple(spans),
        )

    def _could_judge(self, view: TextFeatures) -> bool:
        """Whether a known word is one the strategy could have judged. It
        is no evidence, but the text is not too little to go by."""
        return any(
            not piece.weight
            and not piece.allowed
            and self._ask(piece.word).applicable
            for piece in view.pieces
        )

    def _over_stream(self, view: TextFeatures) -> Evidence:
        """One answer about all words in order, trusted less when the text
        is short or most of it is known."""
        words = [piece.word for piece in view.pieces if not piece.allowed]
        answer = self._evaluate_features(TextFeatures(" ".join(words)))
        if not answer.applicable:
            return answer
        doubtful = fsum(len(p.word) * p.weight for _, p in view.judged)
        trust = view.letters / (view.letters + 3.0)
        share = min(1.0, 3.0 * doubtful / view.letters)
        return replace(answer, score=answer.score * trust * share)

    def _share(self) -> float:
        """The share of the text's letters that evidence must exceed."""
        return SHARE

    def _ask(self, word: str) -> Evidence:
        """The strategy's own rule on one lowercase word, remembered."""
        if len(word) > CACHED_LETTERS:
            return self._evaluate_features(TextFeatures(word))
        ask = self.__dict__.get(_WORD_CACHE)
        if ask is None:
            ask = lru_cache(maxsize=8192)(
                lambda word: self._evaluate_features(word_features(word))
            )
            self.__dict__[_WORD_CACHE] = ask
        return cast(Evidence, ask(word))

    def __getstate__(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != _WORD_CACHE}

    def _subject(self, features: TextFeatures) -> str:
        """The text this strategy judges: allowlisted words blanked out
        unless the class opts out."""
        return features.scrubbed if self.scrub_allowlist else features.text

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = self._subject(features)
        if not text.strip():
            return Evidence(0.0, False, "insufficient_evidence")
        judges = self._judges if self.kind in _LAYER_KINDS else self.applicable
        if not judges(text):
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
        if self.kind in _LAYER_KINDS:
            return super().applicable(text)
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
