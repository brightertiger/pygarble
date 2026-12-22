"""Public strategy names and lazy factories; no model data loads here."""

from enum import Enum
from importlib import import_module
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Type, cast

from .strategies import _EXPORTS
from .strategies.base import BaseStrategy


class Strategy(Enum):
    CONTROL_CHARACTERS = "control_characters"
    LOCAL_ANOMALY = "local_anomaly"
    PATTERN_MATCHING = "pattern_matching"
    ENTROPY_BASED = "entropy_based"
    VOWEL_RATIO = "vowel_ratio"
    KEYBOARD_PATTERN = "keyboard_pattern"
    MARKOV_CHAIN = "markov_chain"
    NGRAM_FREQUENCY = "ngram_frequency"
    WORD_LOOKUP = "word_lookup"
    SYMBOL_RATIO = "symbol_ratio"
    REPETITION = "repetition"
    HEX_STRING = "hex_string"
    MOJIBAKE = "mojibake"
    PRONOUNCEABILITY = "pronounceability"
    UNICODE_SCRIPT = "unicode_script"
    BIGRAM_PROBABILITY = "bigram_probability"
    LETTER_POSITION = "letter_position"
    CONSONANT_SEQUENCE = "consonant_sequence"
    VOWEL_PATTERN = "vowel_pattern"
    LETTER_FREQUENCY = "letter_frequency"
    RARE_TRIGRAM = "rare_trigram"
    FUNCTION_WORD_DENSITY = "function_word_density"
    AFFIX_DETECTION = "affix_detection"
    ZIPF_CONFORMITY = "zipf_conformity"
    WORD_COLLOCATION = "word_collocation"
    LOG_LIKELIHOOD_RATIO = "log_likelihood_ratio"
    WORD_ANOMALY = "word_anomaly"
    KEYBOARD_ADJACENCY = "keyboard_adjacency"
    CROSS_PARSING = "cross_parsing"
    PRIMED_COMPRESSION = "primed_compression"
    NGRAM_RANK = "ngram_rank"
    PERMUTATION_TEST = "permutation_test"
    NEURAL = "neural"
    NGRAM_CLASSIFIER = "ngram_classifier"
    SUBWORD_CLASSIFIER = "subword_classifier"


# Module name -> class name. pronounceability exports its class under two
# names; options.PARAMETERS is keyed by the original one.
_CLASS_NAMES = {
    module: name
    for name, module in _EXPORTS.items()
    if name != "PronounceabilityStrategy"
}
# Each strategy's module is named after its value.
_IMPLEMENTATIONS = {
    strategy: (strategy.value, _CLASS_NAMES[strategy.value])
    for strategy in Strategy
}

# Learned-model strategies. They are in no profile and no null-score table,
# and tools that run every statistical strategy (data generation, the
# preprint study, the all-strategy tests) skip them.
LEARNED: FrozenSet[Strategy] = frozenset(
    {Strategy.NEURAL, Strategy.NGRAM_CLASSIFIER, Strategy.SUBWORD_CLASSIFIER}
)


if TYPE_CHECKING:
    STRATEGY_MAP: Dict[Strategy, Type[BaseStrategy]]


def strategy_class(strategy: Strategy) -> Type[BaseStrategy]:
    """Import one strategy class; the rest stay unloaded."""
    built = globals().get("STRATEGY_MAP")
    if built is not None:
        # Once built, the public dict is authoritative, as in 0.8.0.
        return cast(Type[BaseStrategy], built[strategy])
    module, name = _IMPLEMENTATIONS[strategy]
    return cast(
        Type[BaseStrategy],
        getattr(import_module(".strategies." + module, __package__), name),
    )


def __getattr__(name: str) -> Any:
    # STRATEGY_MAP is a plain dict, built on first access because building
    # it imports every strategy module.
    if name != "STRATEGY_MAP":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    built = {key: strategy_class(key) for key in _IMPLEMENTATIONS}
    return globals().setdefault("STRATEGY_MAP", built)


def __dir__() -> List[str]:
    return sorted(set(globals()) | {"STRATEGY_MAP"})
