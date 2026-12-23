"""Detect raw control/decoding artifacts without English normalization."""

import unicodedata
from typing import Any, List

from ...validation import parameter_value, positive_int
from ..analysis import Evidence, Span
from ..pieces import damage_score
from ..preprocessing import TextFeatures, is_artifact
from .base import BaseStrategy, EvidenceStrategy, Kind  # noqa: F401


class ControlCharactersStrategy(EvidenceStrategy):
    """Control characters, lone surrogates, U+FFFD and stacked marks.

    Args:
        max_combining_run: longest run of combining marks that is normal
            (default 8)
        by_amount: grade by how many characters are damaged instead of
            whether any is (default False; the English profiles set it, so
            one stray character is reported but does not decide)
    """

    kind = Kind.RAW
    # Class default keeps pickles from earlier releases loadable.
    by_amount = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_combining_run = positive_int(
            "max_combining_run", kwargs.get("max_combining_run", 8)
        )
        self.by_amount = parameter_value(
            "by_amount", kwargs.get("by_amount", False), False
        )

    def evaluate(self, features: TextFeatures) -> Evidence:
        # str.strip() removes VT, FF, U+001C-U+001F and NEL, so the base
        # empty-input shortcut would hide text made only of them.
        text = features.text
        self._validate_input(text)
        if text.strip() or not any(is_artifact(char) for char in text):
            return super().evaluate(features)
        if self._is_extremely_long_string(text):
            return Evidence(1.0, True, "explicit_length_policy")
        return self._evaluate_features(features)

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        if features.canonical is features:
            return Evidence(0.0, True, "raw_unicode_artifacts")  # plain text
        spans: List[Span] = []
        run = 0
        for index, char in enumerate(features.text):
            if is_artifact(char):
                spans.append(
                    Span(index, index + 1, "control_or_decoding_artifact")
                )
            if unicodedata.combining(char):
                run += 1
            else:
                if run > self.max_combining_run:
                    spans.append(
                        Span(index - run, index, "excessive_combining_marks")
                    )
                run = 0
        if run > self.max_combining_run:
            spans.append(
                Span(
                    len(features.text) - run,
                    len(features.text),
                    "excessive_combining_marks",
                )
            )
        score = 0.9 if spans else 0.0
        if spans and self.by_amount:
            damaged = sum(span.end - span.start for span in spans)
            score = damage_score(damaged, features.canonical.letters)
        return Evidence(score, True, "raw_unicode_artifacts", tuple(spans))
