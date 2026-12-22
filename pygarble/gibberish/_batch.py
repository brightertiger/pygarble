"""The scoring methods both detectors share."""

from typing import Callable, List, Optional, TypeVar, Union, overload

from ..validation import process_input
from .analysis import Analysis

T = TypeVar("T")


class _TextMethods:
    """Public methods over one text or a list of texts.

    A detector supplies _analyze_single, _score_single and _decision_score,
    and its own ``score`` alias, which must follow any predict_proba override.
    """

    threshold: float
    threads: Optional[int]
    timeout_per_text: Optional[float]
    max_input_length: Optional[int]

    def _analyze_single(self, text: str) -> Analysis:
        raise NotImplementedError

    def _score_single(self, text: str) -> float:
        raise NotImplementedError

    def _decision_score(self, text: str) -> float:
        """What predict compares with the threshold; -inf on abstention."""
        raise NotImplementedError

    def _predict_single(self, text: str) -> bool:
        return self._decision_score(text) >= self.threshold

    def _each(
        self, X: Union[str, List[str]], function: Callable[[str], T]
    ) -> Union[T, List[T]]:
        return process_input(
            X,
            function,
            self.threads,
            self.timeout_per_text,
            self.max_input_length,
        )

    def _decision_scores(self, texts: List[str]) -> Union[float, List[float]]:
        return self._each(texts, self._decision_score)

    @overload
    def analyze(self, X: str) -> Analysis: ...

    @overload
    def analyze(self, X: List[str]) -> List[Analysis]: ...

    def analyze(
        self, X: Union[str, List[str]]
    ) -> Union[Analysis, List[Analysis]]:
        return self._each(X, self._analyze_single)

    @overload
    def predict(self, X: str) -> bool: ...

    @overload
    def predict(self, X: List[str]) -> List[bool]: ...

    def predict(self, X: Union[str, List[str]]) -> Union[bool, List[bool]]:
        return self._each(X, self._predict_single)

    @overload
    def predict_proba(self, X: str) -> float: ...

    @overload
    def predict_proba(self, X: List[str]) -> List[float]: ...

    def predict_proba(
        self, X: Union[str, List[str]]
    ) -> Union[float, List[float]]:
        """Return a heuristic score, not a calibrated probability."""
        return self._each(X, self._score_single)
