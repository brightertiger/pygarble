"""One call that screens text for secrets, PII, profanity and gibberish."""

from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Mapping,
    Optional,
    Tuple,
    cast,
)

# CATEGORIES, Detector, positive_int and unit_interval were importable from
# this module before option resolution moved to screening._options.
from .findings import CATEGORIES, Finding, Redaction, ScanReport
from .screening import _options
from .screening._engine import ScanEngine
from .screening.base import Detector  # noqa: F401
from .screening.base import ScreeningDetector as _ScreeningDetector
from .validation import positive_int, unit_interval  # noqa: F401

DEFAULT_CATEGORIES = CATEGORIES
GIBBERISH_KINDS = frozenset({"garbled"})


def _all_kinds() -> Dict[str, FrozenSet[str]]:
    """Each category's built-in kinds, in CATEGORIES order."""
    return {**_options.RULE_KINDS, "gibberish": GIBBERISH_KINDS}


def _check_profile(profile: str) -> None:
    from .gibberish.ensemble import PROFILES

    if profile not in PROFILES:
        raise ValueError(
            f"unknown profile: {profile}; valid: {', '.join(PROFILES)}"
        )


class _Gibberish:
    category = "gibberish"

    def __init__(
        self,
        profile: str,
        threshold: float,
        allowlist: Optional[Iterable[str]],
        max_input_length: Optional[int],
    ) -> None:
        from .gibberish.ensemble import EnsembleDetector

        self.detector = EnsembleDetector(
            profile=profile,
            threshold=threshold,
            allowlist=allowlist,
            max_input_length=max_input_length,
        )

    def detect(self, text: str) -> Tuple[Finding, ...]:
        from .gibberish.analysis import Analysis

        analysis = cast(Analysis, self.detector.analyze(text))
        if not analysis.garbled:
            return ()
        return (
            Finding(
                "gibberish",
                "garbled",
                0,
                len(text),
                min(1.0, max(0.0, float(analysis.score))),
                analysis.status,
            ),
        )


class Scanner(ScanEngine):
    """Screen text for secrets, PII, profanity and gibberish.

    pygarble.screening.Scanner plus the gibberish category: the same
    options, backends and custom detectors, and an English gibberish
    ensemble configured by profile, threshold and allowlist.
    min_confidence gates the rule categories; gibberish is gated by
    threshold. builtin=False drops every built-in detector, the gibberish
    ensemble included.
    """

    def __init__(
        self,
        categories: Iterable[str] = DEFAULT_CATEGORIES,
        *,
        min_confidence: float = 0.5,
        kinds: Optional[Iterable[str]] = None,
        exclude_kinds: Iterable[str] = (),
        locales: Iterable[str] = ("us", "uk", "in"),
        profile: str = "english",
        threshold: float = 0.5,
        allowlist: Optional[Iterable[str]] = None,
        profanity_allowlist: Optional[Iterable[str]] = None,
        secrets_without_context: bool = False,
        max_input_length: Optional[int] = None,
        backends: Iterable[str] = (),
        backend_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
        detectors: Iterable[_ScreeningDetector] = (),
        builtin: bool = True,
        profanity_tiers: Iterable[str] = ("strong", "mild"),
    ) -> None:
        options = _options.resolve_options(
            categories,
            _all_kinds(),
            min_confidence=min_confidence,
            max_input_length=max_input_length,
            locales=locales,
            backends=backends,
            backend_options=backend_options,
            detectors=detectors,
            kinds=kinds,
            exclude_kinds=exclude_kinds,
            profanity_allowlist=profanity_allowlist,
        )
        # Validated even when gibberish is not selected, so a typo fails
        # the same way whatever the categories.
        threshold = unit_interval("threshold", threshold)
        _check_profile(profile)
        found = _options.build_detectors(
            options,
            builtin=builtin,
            profanity_tiers=profanity_tiers,
            secrets_without_context=secrets_without_context,
            check_unselected=False,
        )
        if (
            builtin
            and "gibberish" in options.categories
            and "garbled" in options.selected
        ):
            found.append(
                _Gibberish(
                    profile, threshold, allowlist, options.max_input_length
                )
            )
        self._install(options, found)


def _freeze(value: Any) -> Any:
    # The type is part of the key: True == 1 and 1 == 1.0, but Scanner
    # validates them differently.
    if isinstance(value, (list, tuple, set, frozenset)):
        return (type(value), tuple(_freeze(v) for v in value))
    return (type(value), value)


_CACHE: Dict[Tuple[Tuple[str, Any], ...], Scanner] = {}
_CACHE_LIMIT = 32


def _cached(kwargs: Dict[str, Any]) -> Scanner:
    if kwargs.get("detectors") or kwargs.get("backend_options"):
        # User objects: their own == and hash say nothing about what they
        # detect, and caching would keep them alive. Build a fresh scanner.
        return Scanner(**kwargs)
    key = tuple(sorted((k, _freeze(v)) for k, v in kwargs.items()))
    try:
        hash(key)
    except TypeError:
        # An unhashable option (e.g. a dict) is passed to Scanner as is.
        return Scanner(**kwargs)
    scanner = _CACHE.get(key)
    if scanner is None:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        scanner = Scanner(**kwargs)
        _CACHE[key] = scanner
    return scanner


def scan(text: str, **kwargs: Any) -> ScanReport:
    return _cached(kwargs).scan(text)


def redact(
    text: str,
    *,
    mode: str = "placeholder",
    placeholder: str = "[{KIND}]",
    mask_char: str = "*",
    categories: Optional[Iterable[str]] = None,
    **kwargs: Any,
) -> Redaction:
    return _cached(kwargs).redact(
        text,
        mode=mode,
        placeholder=placeholder,
        mask_char=mask_char,
        categories=categories,
    )
