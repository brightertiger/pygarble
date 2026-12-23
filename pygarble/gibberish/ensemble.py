"""Deterministic aggregation with explicit English profiles."""

import math
import warnings
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from typing import overload as _overload

from ..validation import process_input  # noqa: F401  (importable from here)
from ..validation import finite_number, reject_string
from ._batch import _TextMethods
from .analysis import Analysis, Signal
from .detector import GarbleDetector, _resolve_strategy
from .fisher import combined_p_value, fisher_score, tail_p_value
from .options import (
    _external_stacklevel,
    accepted_options,
    unknown_options,
    warn_unknown_options,
)
from .preprocessing import TextFeatures
from .registry import Strategy, strategy_class

LEGACY_STRATEGIES = (
    Strategy.MARKOV_CHAIN,
    Strategy.LOG_LIKELIHOOD_RATIO,
    Strategy.WORD_ANOMALY,
)
PROFILES = {
    "english": LEGACY_STRATEGIES
    + (
        Strategy.MOJIBAKE,
        Strategy.KEYBOARD_ADJACENCY,
        Strategy.CONTROL_CHARACTERS,
    ),
    "english_extended": LEGACY_STRATEGIES
    + (
        Strategy.MOJIBAKE,
        Strategy.KEYBOARD_ADJACENCY,
        Strategy.CONTROL_CHARACTERS,
        Strategy.PATTERN_MATCHING,
        Strategy.LOCAL_ANOMALY,
        Strategy.REPETITION,
    ),
    "legacy": LEGACY_STRATEGIES,
    "corruption": (Strategy.MOJIBAKE, Strategy.CONTROL_CHARACTERS),
    "spoofing": (Strategy.UNICODE_SCRIPT,),
    # Degenerate model output: loops, encoding damage, dense token salad.
    # Deliberately excludes the Markov/word-anomaly members so technical
    # prose, code and product names stay quiet.
    "llm_output": (
        Strategy.REPETITION,
        Strategy.CONTROL_CHARACTERS,
        Strategy.MOJIBAKE,
        Strategy.LOCAL_ANOMALY,
    ),
    # Opt-in fusion of word, character and phrase evidence, each read
    # against the synthetic English null and combined by Fisher's method.
    "english_fusion": (
        Strategy.WORD_LOOKUP,
        Strategy.LOG_LIKELIHOOD_RATIO,
        Strategy.CROSS_PARSING,
    ),
}
# Member settings a profile applies under the user's own. The everyday
# English profiles ask whether the text can be read, so they weigh how much of
# it is damaged; corruption and llm_output ask whether any of it is.
_DAMAGE_BY_AMOUNT: Dict[Strategy, Dict[str, Any]] = {
    Strategy.MOJIBAKE: {"by_amount": True},
    Strategy.CONTROL_CHARACTERS: {"by_amount": True},
}
PROFILE_STRATEGY_KWARGS: Dict[str, Dict[Strategy, Dict[str, Any]]] = {
    "english": _DAMAGE_BY_AMOUNT,
    "english_extended": _DAMAGE_BY_AMOUNT,
}
# Profiles whose default voting is not "any".
PROFILE_VOTING = {"english_fusion": "fisher"}
VOTING_MODES = ("majority", "any", "all", "average", "weighted", "fisher")
DEFAULT_FISHER_ALPHA = 0.001


def _resolve_members(
    profile: Optional[str],
    strategies: Optional[List[Union[Strategy, str]]],
) -> Tuple[str, List[Strategy]]:
    """The profile name and the member strategies it selects."""
    if profile is not None and strategies is not None:
        raise ValueError("use either profile or strategies")
    reject_string("strategies", strategies, "strategy names")
    name = profile or ("english" if strategies is None else "custom")
    if strategies is None:
        if name not in PROFILES:
            raise ValueError(
                f"unknown profile: {name}; "
                f"choose from {', '.join(sorted(PROFILES))}"
            )
        strategies = list(PROFILES[name])
    if not strategies:
        raise ValueError("strategies must contain at least one strategy")
    members: List[Strategy] = []
    for given in strategies:
        chosen = _resolve_strategy(given) if isinstance(given, str) else given
        if not isinstance(chosen, Strategy):
            raise ValueError(
                "strategies must contain Strategy members or names, "
                f"got {given!r}"
            )
        members.append(chosen)
    return name, members


def _resolve_voting(
    voting: Optional[str], profile: str, weights: Optional[List[float]]
) -> str:
    """The voting rule, from the argument or the profile's default."""
    if voting is None:
        voting = (
            "majority"
            if profile == "custom"
            else PROFILE_VOTING.get(profile, "any")
        )
    if voting not in VOTING_MODES:
        raise ValueError(
            "voting must be majority, any, all, average, weighted, "
            "or fisher"
        )
    if voting == "weighted" and weights is None:
        raise ValueError("weights required when voting='weighted'")
    if voting != "weighted" and weights is not None:
        warnings.warn(
            "weights are ignored unless voting='weighted'; this will "
            "become an error in a future release",
            FutureWarning,
            stacklevel=_external_stacklevel(),
        )
    return voting


def _resolve_fisher_alpha(fisher_alpha: Optional[float], voting: str) -> float:
    if fisher_alpha is None:
        return DEFAULT_FISHER_ALPHA
    alpha = finite_number("fisher_alpha", fisher_alpha)
    if not 0 < alpha < 1:
        raise ValueError("fisher_alpha must be between 0 and 1")
    if voting != "fisher":
        warnings.warn(
            "fisher_alpha is ignored unless voting='fisher'; this "
            "will become an error in a future release",
            FutureWarning,
            stacklevel=_external_stacklevel(),
        )
    return alpha


def _fisher_tails(
    voting: str, members: List[Strategy]
) -> Tuple[Dict[str, Sequence[float]], Sequence[float]]:
    """Each member's null tail and the shared p-value grid (fisher only)."""
    if voting != "fisher":
        return {}, ()
    # A repeated member is perfectly dependent on itself, and Fisher's
    # method would count its evidence twice.
    if len(set(members)) != len(members):
        raise ValueError(
            "voting='fisher' does not accept duplicate strategies"
        )
    from ..data import SCORE_NULL_TAILS, TAIL_GRID

    untabled = [s.value for s in members if s.value not in SCORE_NULL_TAILS]
    if untabled:
        raise ValueError(
            "voting='fisher' has no null-score table for "
            + ", ".join(untabled)
        )
    return {s.value: SCORE_NULL_TAILS[s.value] for s in members}, TAIL_GRID


def _resolve_weights(
    weights: Optional[List[float]],
    members: List[Strategy],
    default_set: bool,
) -> List[float]:
    if weights is not None and len(weights) != len(members):
        hint = (
            "; the default ensemble grew since 0.8.0, use "
            "profile='legacy' for the 0.8.0 set"
            if default_set
            else ""
        )
        counted = (
            f"{len(weights)} weight{'s' * (len(weights) != 1)} for "
            f"{len(members)} strateg{'ies' if len(members) != 1 else 'y'}"
        )
        raise ValueError(
            "weights must have same length as strategies "
            f"(got {counted}{hint})"
        )
    resolved = [
        finite_number("weights", weight)
        for weight in (
            weights if weights is not None else [1.0] * len(members)
        )
    ]
    if any(weight < 0 for weight in resolved):
        raise ValueError("weights must be non-negative")
    if not any(resolved):
        raise ValueError("weights must not all be zero")
    return resolved


def _resolve_member_options(
    strategy_kwargs: Optional[Mapping[Strategy, Mapping[str, Any]]],
    members: List[Strategy],
    shared: Mapping[str, Any],
) -> Dict[Strategy, Dict[str, Any]]:
    """Per-member options keyed by Strategy; warns on unknown settings."""
    options: Dict[Strategy, Dict[str, Any]] = {
        (_resolve_strategy(key) if isinstance(key, str) else key): dict(value)
        for key, value in (strategy_kwargs or {}).items()
    }
    if any(strategy not in members for strategy in options):
        raise ValueError("strategy_kwargs contains a strategy not selected")
    accepted_by_any = set()
    for strategy in members:
        accepted = accepted_options(_class_name(strategy))
        accepted_by_any |= set(shared) if accepted is None else set(accepted)
    warn_unknown_options(
        "EnsembleDetector (no selected strategy accepts them)",
        sorted(set(shared) - accepted_by_any),
    )
    for strategy, member_options in options.items():
        name = _class_name(strategy)
        warn_unknown_options(name, unknown_options(name, member_options))
    return options


def _class_name(strategy: Strategy) -> str:
    return strategy_class(strategy).__name__


def _merged_options(
    strategy: Strategy,
    profile: str,
    shared: Mapping[str, Any],
    own: Mapping[str, Any],
) -> Dict[str, Any]:
    """Profile defaults < shared kwargs < strategy_kwargs, filtered to what
    the member accepts."""
    accepted = accepted_options(_class_name(strategy))
    merged = dict(PROFILE_STRATEGY_KWARGS.get(profile, {}).get(strategy, {}))
    merged.update(
        (key, value)
        for key, value in shared.items()
        if accepted is None or key in accepted
    )
    merged.update(own)
    return {
        key: value
        for key, value in merged.items()
        if accepted is None or key in accepted
    }


def _mean(
    scores: Sequence[float], weights: Optional[Sequence[float]] = None
) -> float:
    """Weighted mean, never outside the scores' own range by rounding.

    Keep the built-in sum: the golden files pin its results. It adds plainly
    before Python 3.12 and with error compensation since.
    """
    if weights is None:
        mean = sum(scores) / len(scores)
    else:
        # Scaling by the largest weight keeps huge finite weights from
        # overflowing the sum.
        scale = max(weights)
        total = sum(weight / scale for weight in weights)
        mean = sum(s * w / scale for s, w in zip(scores, weights)) / total
    return min(max(mean, min(scores)), max(scores))


class EnsembleDetector(_TextMethods):
    """Combine several strategies under one voting rule.

    voting="fisher" reads each applicable member's score against that
    strategy's score distribution on a synthetic English null (word salads
    drawn by word frequency) to get a tail p-value from a coarse grid
    (1.0 down to 0.001), combines them with Fisher's method, and reports
    ``1 - p ** (ln 0.5 / ln fisher_alpha)`` so that the default threshold
    0.5 flags a combined p-value at or below ``fisher_alpha``. The result
    is a heuristic: members are correlated and the null is synthetic, so
    ``fisher_alpha`` is not a guaranteed false-positive rate. The tails
    describe default-constructed strategies on unmodified text; member
    options and allowlists shift scores but not the tails.
    """

    def __init__(
        self,
        strategies: Optional[List[Union[Strategy, str]]] = None,
        threshold: float = 0.5,
        voting: Optional[str] = None,
        weights: Optional[List[float]] = None,
        threads: Optional[int] = None,
        *,
        profile: Optional[str] = None,
        strategy_kwargs: Optional[Mapping[Strategy, Mapping[str, Any]]] = None,
        allowlist: Optional[Iterable[str]] = None,
        max_input_length: Optional[int] = None,
        timeout_per_text: Optional[float] = None,
        fisher_alpha: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        default_set = profile is None and strategies is None
        self.profile, members = _resolve_members(profile, strategies)
        self.voting = _resolve_voting(voting, self.profile, weights)
        self.fisher_alpha = _resolve_fisher_alpha(fisher_alpha, self.voting)
        self._tails, self._tail_grid = _fisher_tails(self.voting, members)
        self.strategies = list(members)
        self.weights = _resolve_weights(weights, members, default_set)
        options = _resolve_member_options(strategy_kwargs, members, kwargs)
        words = (
            list(allowlist)
            if allowlist is not None and not isinstance(allowlist, str)
            else allowlist
        )
        self._detectors = [
            GarbleDetector(
                strategy,
                threshold,
                threads,
                allowlist=words,
                max_input_length=max_input_length,
                timeout_per_text=timeout_per_text,
                strategy_kwargs=_merged_options(
                    strategy, self.profile, kwargs, options.get(strategy, {})
                ),
            )
            for strategy in members
        ]
        first = self._detectors[0]
        self.threshold = first.threshold
        self.threads = first.threads
        self.max_input_length = first.max_input_length
        self.timeout_per_text = first.timeout_per_text
        self.allowlist = first.allowlist
        self.kwargs = dict(kwargs)
        self.strategy_kwargs = options

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Pickles from 0.8.0 predate these attributes.
        legacy = state.get("strategies") == list(LEGACY_STRATEGIES)
        defaults: Dict[str, Any] = {
            "profile": "legacy" if legacy else "custom",
            "fisher_alpha": DEFAULT_FISHER_ALPHA,
            "allowlist": frozenset(),
            "max_input_length": None,
            "timeout_per_text": None,
            "strategy_kwargs": {},
        }
        self.__dict__.update(defaults, **state)
        # The null tables describe this release's scores.
        self._tails, self._tail_grid = _fisher_tails(
            self.voting, self.strategies
        )
        if self.profile not in PROFILES:
            return
        # A profile's members are built again from the options they were
        # given, so they have this release's defaults.
        for strategy, detector in zip(self.strategies, self._detectors):
            instance = detector._strategy_instance
            options = _merged_options(
                strategy, self.profile, instance.kwargs, {}
            )
            detector._strategy_instance = type(instance)(**options)

    def combine(self, scores: Sequence[Optional[float]]) -> Tuple[bool, float]:
        """Decision and score from one score per member, in member order.

        ``None`` marks a member that abstains. This is the vote ``analyze``
        takes, for scores computed earlier; with no voters it returns
        ``(False, 0.0)``.
        """
        if len(scores) != len(self.strategies):
            raise ValueError(
                "scores must have one entry per strategy "
                f"(got {len(scores)} for {len(self.strategies)})"
            )
        given = [
            None if score is None else finite_number("scores", score)
            for score in scores
        ]
        if not all(score is None or 0.0 <= score <= 1.0 for score in given):
            raise ValueError("scores must be between 0 and 1, or None")
        value, score = self._vote(given)
        return value >= self.threshold, score

    def _vote(self, given: Sequence[Optional[float]]) -> Tuple[float, float]:
        """What predict compares with the threshold, and the score."""
        voters = [
            (score, weight, strategy)
            for score, weight, strategy in zip(
                given, self.weights, self.strategies
            )
            if score is not None and (self.voting != "weighted" or weight > 0)
        ]
        if not voters:
            return -math.inf, 0.0
        scores = [score for score, _, _ in voters]
        if self.voting == "weighted":
            score = _mean(scores, [weight for _, weight, _ in voters])
        elif self.voting == "any":
            score = max(scores)
        elif self.voting == "all":
            score = min(scores)
        elif self.voting == "fisher":
            p = combined_p_value(
                [
                    tail_p_value(
                        score, self._tails[strategy.value], self._tail_grid
                    )
                    for score, _, strategy in voters
                ]
            )
            score = fisher_score(p, self.fisher_alpha)
        else:
            score = _mean(scores)
        if self.voting == "majority":
            return self._majority_score(scores), score
        return score, score

    @staticmethod
    def _majority_score(scores: Sequence[float]) -> float:
        """The highest threshold more than half of the scores reach."""
        return sorted(scores, reverse=True)[len(scores) // 2]

    def _signals(self, text: str) -> Tuple[Signal, ...]:
        features = TextFeatures(text, self.allowlist)
        return tuple(
            detector._signal(features) for detector in self._detectors
        )

    def _signal_vote(self, signals: Sequence[Signal]) -> Tuple[float, float]:
        return self._vote([s.score if s.applicable else None for s in signals])

    def _decision_score(self, text: str) -> float:
        return self._signal_vote(self._signals(text))[0]

    def _score_single(self, text: str) -> float:
        return self._analyze_single(text).score

    def _analyze_single(self, text: str) -> Analysis:
        signals = self._signals(text)
        value, score = self._signal_vote(signals)
        decision = value >= self.threshold
        abstained = value == -math.inf
        return Analysis(
            decision,
            score,
            (
                "garbled"
                if decision
                else ("insufficient_evidence" if abstained else "clean")
            ),
            signals,
            self.profile,
            "+".join(
                dict.fromkeys(
                    d._strategy_instance.model_version()
                    for d in self._detectors
                )
            ),
        )

    def _predict_single(self, text: str) -> bool:
        if self.voting not in ("any", "all"):
            return super()._predict_single(text)
        features = TextFeatures(text, self.allowlist)
        applicable = False
        for detector in self._detectors:
            evidence = detector._strategy_instance.evaluate(features)
            if not evidence.applicable:
                continue
            applicable = True
            vote = evidence.score >= self.threshold
            if self.voting == "any" and vote:
                return True
            if self.voting == "all" and not vote:
                return False
        return applicable and self.voting == "all"

    @_overload
    def predict_proba(self, X: str) -> float: ...

    @_overload
    def predict_proba(self, X: List[str]) -> List[float]: ...

    def predict_proba(
        self, X: Union[str, List[str]]
    ) -> Union[float, List[float]]:
        """Heuristic aggregate.

        Under voting='majority' the decision counts member votes, so
        Analysis.garbled can be True while Analysis.score is below threshold.
        Under voting='fisher' the score maps the combined null p-value;
        it is not the probability that the text is garbled.
        """
        return super().predict_proba(X)

    score = predict_proba


def __getattr__(name: str) -> Any:
    # Earlier releases exported STRATEGY_MAP here; build it only when asked.
    if name == "STRATEGY_MAP":
        from . import registry

        return registry.STRATEGY_MAP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
