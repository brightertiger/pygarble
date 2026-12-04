__version__ = "0.11.0"
__author__ = "Ujjwal Singh Rao"
__email__ = "ujjwalsrao@gmail.com"

from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any
from typing import List as _List

from .gibberish.analysis import Analysis, Signal, Span

if _TYPE_CHECKING:
    from .gibberish.calibration import CalibrationReport as CalibrationReport
    from .gibberish.calibration import ThresholdPoint as ThresholdPoint
    from .gibberish.calibration import calibrate as calibrate
    from .gibberish.core import EnsembleDetector as EnsembleDetector
    from .gibberish.core import GarbleDetector as GarbleDetector
    from .gibberish.core import Strategy as Strategy

_LAZY = {
    "GarbleDetector": ("gibberish.core", "GarbleDetector"),
    "EnsembleDetector": ("gibberish.core", "EnsembleDetector"),
    "Strategy": ("gibberish.core", "Strategy"),
    "CalibrationReport": ("gibberish.calibration", "CalibrationReport"),
    "ThresholdPoint": ("gibberish.calibration", "ThresholdPoint"),
    "calibrate": ("gibberish.calibration", "calibrate"),
}

# Exported by 0.9 to 0.11; screening was removed after 0.11.
_REMOVED = frozenset(
    {
        "Finding",
        "ScanReport",
        "Redaction",
        "Scanner",
        "scan",
        "redact",
        "SecretsDetector",
        "PIIDetector",
        "ProfanityDetector",
    }
)

__all__ = [
    "GarbleDetector",
    "Strategy",
    "EnsembleDetector",
    "__version__",
    "Analysis",
    "Signal",
    "Span",
    "CalibrationReport",
    "ThresholdPoint",
    "calibrate",
]


def __getattr__(name: str) -> _Any:
    if name in _REMOVED:
        raise AttributeError(
            f"pygarble.{name} was removed: screening (secrets, PII, "
            "profanity, redaction) was removed after pygarble 0.11; pin "
            '"pygarble<0.12" to keep using it'
        )
    if name not in _LAZY:
        raise AttributeError(name)
    from importlib import import_module

    module, attr = _LAZY[name]
    try:
        imported = import_module("." + module, __name__)
    except ImportError as exc:
        raise AttributeError(name) from exc
    value = getattr(imported, attr)
    globals()[name] = value
    return value


def __dir__() -> _List[str]:
    # Lazy names are listed before first use, so they tab-complete.
    return sorted(set(globals()) | set(__all__))
