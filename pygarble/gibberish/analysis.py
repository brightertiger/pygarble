"""Immutable, serializable explanations. Scores are not probabilities."""

from dataclasses import dataclass
from typing import Tuple

# The inference contract of the built-in statistical strategies. Learned
# strategies report their own model (BaseStrategy.model_version).
MODEL_VERSION = "english-v3"

# Span reasons that mean damaged characters, not unlikely words.
DAMAGE_REASONS = frozenset(
    {
        "control_or_decoding_artifact",
        "excessive_combining_marks",
        "mojibake_sequence",
    }
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    reason: str


@dataclass(frozen=True)
class Evidence:
    score: float
    applicable: bool = True
    reason: str = "heuristic_score"
    spans: Tuple[Span, ...] = ()


@dataclass(frozen=True)
class Signal:
    strategy: str
    score: float
    applicable: bool
    reason: str
    spans: Tuple[Span, ...] = ()


@dataclass(frozen=True)
class Analysis:
    garbled: bool
    score: float
    status: str
    signals: Tuple[Signal, ...]
    profile: str
    model_version: str = MODEL_VERSION

    @property
    def spans(self) -> Tuple[Span, ...]:
        return tuple(
            sorted(
                {span for signal in self.signals for span in signal.spans},
                key=lambda span: (span.start, span.end, span.reason),
            )
        )

    @property
    def damage(self) -> Tuple[Span, ...]:
        """The spans that are encoding damage: control and replacement
        characters, mojibake, stacked marks. They are listed whatever the
        verdict, and only by a detector with a member that looks for them
        (``mojibake`` or ``control_characters``)."""
        return tuple(s for s in self.spans if s.reason in DAMAGE_REASONS)
