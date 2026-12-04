"""Shared execution and redaction for screening and the legacy scanner."""

from typing import (
    TYPE_CHECKING,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)

from ..findings import CATEGORIES, Finding, Redaction, ScanReport, sort_key
from ..redaction import render
from ..validation import reject_string
from .base import Detector

if TYPE_CHECKING:
    from ._options import ScanOptions

NOTHING_TO_SCAN = (
    "nothing to scan for: no kind of the selected categories is left after "
    "kinds, exclude_kinds, locales, secrets_without_context, builtin, "
    "backends and detectors"
)


def _names(label: str, value: Iterable[str]) -> Iterable[str]:
    reject_string(label, value)
    return value


class ScanEngine:
    """Scanning and redaction over a validated set of detectors."""

    categories: Tuple[str, ...]
    min_confidence: float
    max_input_length: Optional[int]
    _detectors: List[Detector]

    def _install(
        self, options: "ScanOptions", detectors: List[Detector]
    ) -> None:
        """Adopt validated options and the detectors built from them."""
        if not detectors:
            raise ValueError(NOTHING_TO_SCAN)
        self.categories = options.categories
        self.min_confidence = options.min_confidence
        self.max_input_length = options.max_input_length
        self._detectors = detectors

    def _check(self, text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if (
            self.max_input_length is not None
            and len(text) > self.max_input_length
        ):
            raise ValueError("text exceeds max_input_length")

    def _collect(
        self, text: str, detectors: Sequence[Detector]
    ) -> Tuple[Finding, ...]:
        """Findings of the detectors in text order. Two detectors that
        report the same kind over the same span (a rule and a backend)
        yield one finding: the more confident, then the greater reason."""
        best: Dict[Tuple[str, str, int, int], Finding] = {}
        for detector in detectors:
            for finding in detector.detect(text):
                key = (
                    finding.category,
                    finding.kind,
                    finding.start,
                    finding.end,
                )
                current = best.get(key)
                if current is None or (finding.confidence, finding.reason) > (
                    current.confidence,
                    current.reason,
                ):
                    best[key] = finding
        return _drop_url_emails(tuple(sorted(best.values(), key=sort_key)))

    def _scan_one(self, text: str) -> ScanReport:
        self._check(text)
        ordered = self._collect(text, self._detectors)
        if not ordered:
            return ScanReport((), False, len(text))
        flagged = any(
            f.confidence >= self.min_confidence or f.category == "gibberish"
            for f in ordered
        )
        return ScanReport(ordered, flagged, len(text))

    def scan(self, text: str) -> ScanReport:
        return self._scan_one(text)

    def scan_batch(self, texts: Sequence[str]) -> List[ScanReport]:
        if isinstance(texts, str) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        return [self._scan_one(text) for text in texts]

    def iter_scan(self, texts: Iterable[str]) -> Iterator[ScanReport]:
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of strings")
        return (self._scan_one(text) for text in texts)

    def redact(
        self,
        text: str,
        *,
        mode: str = "placeholder",
        placeholder: str = "[{KIND}]",
        mask_char: str = "*",
        categories: Optional[Iterable[str]] = None,
    ) -> Redaction:
        allowed = (
            frozenset(c for c in self.categories if c != "gibberish")
            if categories is None
            else frozenset(_names("categories", categories))
        )
        unknown = sorted(allowed - frozenset(CATEGORIES))
        if unknown:
            raise ValueError(f"unknown category: {', '.join(unknown)}")
        # Gibberish is never redacted, so its ensemble is never run here.
        detectors = [
            d
            for d in self._detectors
            if d.category in allowed and d.category != "gibberish"
        ]
        if not detectors:
            raise ValueError(
                "nothing to redact: no rule category (secrets, pii, "
                "profanity) is both selected by this Scanner and allowed "
                "by categories"
            )
        self._check(text)
        chosen = [
            f
            for f in self._collect(text, detectors)
            if f.confidence >= self.min_confidence
        ]
        return render(text, chosen, mode, placeholder, mask_char)


def _drop_url_emails(ordered: Tuple[Finding, ...]) -> Tuple[Finding, ...]:
    """Drop email findings overlapping a url_credentials span: in
    "https://user:pass@host.tld" the "pass@host.tld" part is a password
    and a host, not an address. ordered is sorted by start; one sweep."""
    # Intentional: applies only when the url_credentials finding is reported.
    urls: List[List[int]] = []
    for f in ordered:
        if f.kind != "url_credentials":
            continue
        if urls and f.start <= urls[-1][1]:
            urls[-1][1] = max(urls[-1][1], f.end)
        else:
            urls.append([f.start, f.end])
    if not urls:
        return ordered
    kept: List[Finding] = []
    index = 0
    for f in ordered:
        if f.kind == "email":
            while index < len(urls) and urls[index][1] <= f.start:
                index += 1
            if index < len(urls) and urls[index][0] < f.end:
                continue
        kept.append(f)
    return tuple(kept)
