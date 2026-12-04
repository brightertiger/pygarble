"""Compose built-in rules and explicitly selected local backends."""

from typing import Any, Iterable, Mapping, Optional

# Finding, sort_key, positive_int, unit_interval, BackendError, Detector,
# the detector classes, their ALL_KINDS and locale_kinds were importable
# from this module before option resolution moved to _options; they stay.
from ..findings import Finding, Redaction, ScanReport, sort_key  # noqa: F401
from ..validation import positive_int, unit_interval  # noqa: F401
from . import _options
from ._engine import ScanEngine
from .base import BackendError, Detector, ScreeningDetector  # noqa: F401
from .pii import ALL_KINDS as PII_KINDS  # noqa: F401
from .pii import PIIDetector, locale_kinds  # noqa: F401
from .profanity import ALL_KINDS as PROFANITY_KINDS  # noqa: F401
from .profanity import ProfanityDetector  # noqa: F401
from .secrets import ALL_KINDS as SECRET_KINDS  # noqa: F401
from .secrets import SecretsDetector  # noqa: F401

CATEGORIES = _options.RULE_CATEGORIES


class Scanner(ScanEngine):
    """Screen secrets, PII and profanity; no gibberish model is loaded.

    Backends supplement built-in rules. Set builtin=False to use only
    backends/custom detectors. Construct once and reuse for throughput.
    """

    def __init__(
        self,
        categories: Iterable[str] = CATEGORIES,
        *,
        backends: Iterable[str] = (),
        backend_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
        detectors: Iterable[ScreeningDetector] = (),
        builtin: bool = True,
        min_confidence: float = 0.5,
        kinds: Optional[Iterable[str]] = None,
        exclude_kinds: Iterable[str] = (),
        locales: Iterable[str] = ("us", "uk", "in"),
        profanity_allowlist: Optional[Iterable[str]] = None,
        profanity_tiers: Iterable[str] = ("strong", "mild"),
        secrets_without_context: bool = False,
        max_input_length: Optional[int] = None,
    ) -> None:
        options = _options.resolve_options(
            categories,
            _options.RULE_KINDS,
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
        self._install(
            options,
            _options.build_detectors(
                options,
                builtin=builtin,
                profanity_tiers=profanity_tiers,
                secrets_without_context=secrets_without_context,
            ),
        )


def scan(text: str, **kwargs: Any) -> ScanReport:
    return Scanner(**kwargs).scan(text)


def redact(
    text: str,
    *,
    mode: str = "placeholder",
    placeholder: str = "[{KIND}]",
    mask_char: str = "*",
    **kwargs: Any,
) -> Redaction:
    return Scanner(**kwargs).redact(
        text, mode=mode, placeholder=placeholder, mask_char=mask_char
    )
