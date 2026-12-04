"""Option resolution and rule-detector construction for both scanners.

pygarble.Scanner (all four categories) and pygarble.screening.Scanner
(the rule categories only) validate their shared options here, in one
order and with one wording, and build the rule detectors, backends and
custom detectors the same way. Gibberish stays in pygarble.scanner so this
module never imports the gibberish package.
"""

from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)

from ..findings import Finding
from ..validation import positive_int, unit_interval
from ._engine import _names
from .base import BackendError, Detector, ScreeningDetector
from .pii import ALL_KINDS as PII_KINDS
from .pii import LOCALES, PIIDetector, locale_kinds
from .profanity import ALL_KINDS as PROFANITY_KINDS
from .profanity import ProfanityDetector
from .secrets import ALL_KINDS as SECRET_KINDS
from .secrets import SecretsDetector

RULE_CATEGORIES = ("secrets", "pii", "profanity")
RULE_KINDS: Dict[str, FrozenSet[str]] = {
    "secrets": SECRET_KINDS,
    "pii": PII_KINDS,
    "profanity": PROFANITY_KINDS,
}

CustomDetector = Tuple[ScreeningDetector, FrozenSet[str]]


class ScanOptions(NamedTuple):
    """Validated scanner options; selected is the set of kinds to report."""

    categories: Tuple[str, ...]
    min_confidence: float
    max_input_length: Optional[int]
    locales: Tuple[str, ...]
    backends: Tuple[str, ...]
    backend_options: Dict[str, Mapping[str, Any]]
    custom: List[CustomDetector]
    selected: FrozenSet[str]
    profanity_allowlist: Optional[Tuple[str, ...]]


def _unknown(label: str, bad: Iterable[str], valid: Iterable[str]) -> str:
    return f"unknown {label}: {', '.join(bad)}; valid: {', '.join(valid)}"


def _categories(
    categories: Iterable[str], valid: Tuple[str, ...]
) -> Tuple[str, ...]:
    chosen = tuple(dict.fromkeys(_names("categories", categories)))
    unknown = [c for c in chosen if c not in valid]
    if unknown:
        raise ValueError(_unknown("category", unknown, valid))
    if not chosen:
        raise ValueError(
            f"at least one category is required; valid: {', '.join(valid)}"
        )
    return chosen


def _locales(locales: Iterable[str]) -> Tuple[str, ...]:
    chosen = tuple(dict.fromkeys(_names("locales", locales)))
    bad = [loc for loc in chosen if loc not in LOCALES]
    if bad:
        raise ValueError(_unknown("locale", bad, LOCALES))
    return chosen


def _backends(
    backends: Iterable[str],
    backend_options: Optional[Mapping[str, Mapping[str, Any]]],
) -> Tuple[Tuple[str, ...], Dict[str, Mapping[str, Any]]]:
    chosen = tuple(dict.fromkeys(_names("backends", backends)))
    if chosen:
        from .backends import BACKENDS

        bad = [name for name in chosen if name not in BACKENDS]
        if bad:
            raise ValueError(_unknown("backend", bad, BACKENDS))
    options = dict(backend_options or {})
    stray = sorted(set(options) - set(chosen))
    if stray:
        raise ValueError(
            "backend_options must name selected backends; not selected: "
            + ", ".join(map(str, stray))
        )
    return chosen, options


def _custom(detectors: Iterable[ScreeningDetector]) -> List[CustomDetector]:
    custom: List[CustomDetector] = []
    for detector in detectors:
        # kinds may be any iterable of names (a set, list, tuple or
        # generator); it is read once here.
        declared = detector.kinds
        if isinstance(declared, str):
            raise ValueError("custom detector kinds must be names")
        try:
            names = tuple(declared) if declared else ()
        except TypeError:
            raise ValueError("custom detector kinds must be names") from None
        if detector.category not in RULE_CATEGORIES or not names:
            raise ValueError(
                "custom detector needs a category ("
                + ", ".join(RULE_CATEGORIES)
                + f") and kinds; got category {detector.category!r}"
            )
        if any(not isinstance(kind, str) or not kind for kind in names):
            raise ValueError("custom detector kinds must be names")
        custom.append((detector, frozenset(names)))
    return custom


def _selected_kinds(
    builtin_kinds: Iterable[FrozenSet[str]],
    backends: Tuple[str, ...],
    custom: List[CustomDetector],
    kinds: Optional[Iterable[str]],
    exclude_kinds: Iterable[str],
) -> FrozenSet[str]:
    known = frozenset().union(*builtin_kinds)
    if backends:
        from .backends import BACKENDS

        for name in backends:
            known |= BACKENDS[name].kinds
    for _, declared in custom:
        known |= declared
    wanted = known if kinds is None else frozenset(_names("kinds", kinds))
    excluded = frozenset(_names("exclude_kinds", exclude_kinds))
    bad = sorted((wanted | excluded) - known)
    if bad:
        raise ValueError(_unknown("kind", bad, sorted(known)))
    return wanted - excluded


def _check_categories_selected(
    chosen: Tuple[str, ...],
    backends: Tuple[str, ...],
    custom: List[CustomDetector],
) -> None:
    """Every backend and custom detector must report into a selected
    category."""
    if backends:
        from .backends import BACKENDS

        for name in backends:
            if BACKENDS[name].category not in chosen:
                raise ValueError("backend category is not selected: " + name)
    for detector, _ in custom:
        if detector.category not in chosen:
            raise ValueError(
                "custom detector category is not selected: "
                + detector.category
            )


def resolve_options(
    categories: Iterable[str],
    category_kinds: Mapping[str, FrozenSet[str]],
    *,
    min_confidence: float,
    max_input_length: Optional[int],
    locales: Iterable[str],
    backends: Iterable[str],
    backend_options: Optional[Mapping[str, Mapping[str, Any]]],
    detectors: Iterable[ScreeningDetector],
    kinds: Optional[Iterable[str]],
    exclude_kinds: Iterable[str],
    profanity_allowlist: Optional[Iterable[str]],
) -> ScanOptions:
    """Validate the options both scanners share.

    category_kinds maps each category the scanner offers to the kinds its
    built-in detector reports; backends and custom detectors add theirs.
    """
    chosen = _categories(categories, tuple(category_kinds))
    confidence = unit_interval("min_confidence", min_confidence)
    limit = (
        None
        if max_input_length is None
        else positive_int("max_input_length", max_input_length)
    )
    chosen_locales = _locales(locales)
    chosen_backends, options = _backends(backends, backend_options)
    custom = _custom(detectors)
    selected = _selected_kinds(
        category_kinds.values(), chosen_backends, custom, kinds, exclude_kinds
    )
    allowlist = (
        None
        if profanity_allowlist is None
        else tuple(_names("profanity_allowlist", profanity_allowlist))
    )
    _check_categories_selected(chosen, chosen_backends, custom)
    return ScanOptions(
        chosen,
        confidence,
        limit,
        chosen_locales,
        chosen_backends,
        options,
        custom,
        selected,
        allowlist,
    )


class _Selected:
    """A detector limited to the selected kinds; an external one (backend
    or custom detector) is also checked and its failures contained."""

    def __init__(
        self,
        detector: Detector,
        kinds: FrozenSet[str],
        external: bool,
        declared: Optional[FrozenSet[str]] = None,
    ) -> None:
        self.category = detector.category
        self.detector = detector
        self.kinds = kinds
        self.declared_kinds = (
            frozenset(getattr(detector, "kinds", kinds))
            if declared is None
            else declared
        )
        self.external = external

    def detect(self, text: str) -> Tuple[Finding, ...]:
        try:
            findings = self.detector.detect(text)
            kept = []
            for finding in findings:
                if self.external:
                    if (
                        not isinstance(finding, Finding)
                        or finding.category != self.category
                        or finding.kind not in self.declared_kinds
                        or type(finding.start) is not int
                        or type(finding.end) is not int
                        or not 0 <= finding.start < finding.end <= len(text)
                        or not isinstance(finding.reason, str)
                    ):
                        raise BackendError("invalid backend finding")
                    unit_interval("confidence", finding.confidence)
                if finding.kind in self.kinds:
                    kept.append(finding)
            return tuple(kept)
        except Exception:
            if not self.external:
                raise
            # External exceptions may contain the scanned value. Never
            # expose them or silently convert an incomplete scan to clean.
            raise BackendError("screening backend failed") from None


def build_detectors(
    options: ScanOptions,
    *,
    builtin: bool,
    profanity_tiers: Iterable[str],
    secrets_without_context: bool,
    check_unselected: bool = True,
) -> List[Detector]:
    """The built-in rule detectors, backends and custom detectors that
    have a selected kind left, in that order.

    profanity_tiers is always validated. With check_unselected the
    profanity allowlist entries are validated even when profanity does not
    run (pygarble.screening.Scanner); without it they are validated only
    when it runs (pygarble.Scanner, whose 0.11.0 behaviour this keeps).
    """
    tiers = tuple(profanity_tiers)

    def profanity() -> ProfanityDetector:
        return ProfanityDetector(
            allowlist=options.profanity_allowlist, tiers=tiers
        )

    eager = profanity() if check_unselected else None
    if eager is None:
        ProfanityDetector(tiers=tiers)  # validates the tiers alone
    found: List[Detector] = []
    if builtin:
        found.extend(
            _builtin_detectors(
                options,
                (lambda: eager) if eager is not None else profanity,
                secrets_without_context,
            )
        )
    found.extend(_backend_detectors(options))
    found.extend(_custom_detectors(options))
    return found


def _builtin_detectors(
    options: ScanOptions,
    profanity: Callable[[], ProfanityDetector],
    secrets_without_context: bool,
) -> List[Detector]:
    selected = options.selected
    chosen = options.categories
    found: List[Detector] = []
    live = selected & (
        SECRET_KINDS
        if secrets_without_context
        else SECRET_KINDS - {"high_entropy_string"}
    )
    if "secrets" in chosen and live:
        secrets = SecretsDetector(
            kinds=selected & SECRET_KINDS,
            without_context=secrets_without_context,
        )
        found.append(_Selected(secrets, live, False))
    live = selected & locale_kinds(options.locales)
    if "pii" in chosen and live:
        pii = PIIDetector(kinds=live, locales=options.locales)
        found.append(_Selected(pii, live, False))
    live = selected & PROFANITY_KINDS
    if "profanity" in chosen and live:
        found.append(_Selected(profanity(), live, False))
    return found


def _backend_detectors(options: ScanOptions) -> List[Detector]:
    found: List[Detector] = []
    for name in options.backends:
        from .backends import BACKENDS

        factory = BACKENDS[name]
        if options.selected & factory.kinds:
            backend = factory(**dict(options.backend_options.get(name, {})))
            live = options.selected & backend.kinds
            if live:
                found.append(_Selected(backend, live, True))
    return found


def _custom_detectors(options: ScanOptions) -> List[Detector]:
    found: List[Detector] = []
    for detector, declared in options.custom:
        live = options.selected & declared
        if live:
            found.append(_Selected(detector, live, True, declared))
    return found
