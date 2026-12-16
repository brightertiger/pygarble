"""Plumbing shared by the learned-model strategies (standard library only).

Optional-package checks that name the extra to install, load errors that
name the file, a numerically safe logistic, and a load-once-per-process
cache for model files.
"""

import math
import re
import threading
from contextlib import contextmanager
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Any, Callable, Dict, Generic, Iterator, Sequence, TypeVar

T = TypeVar("T")


def install_hint(extra: str) -> str:
    return f"this strategy requires pip install 'pygarble[{extra}]'"


def require_packages(extra: str, modules: Sequence[str]) -> None:
    """Raise ImportError, naming the extra, when its packages are not
    installed. Locates the packages without importing them."""
    if any(find_spec(name) is None for name in modules):
        raise ImportError(install_hint(extra))


def import_package(name: str, extra: str) -> ModuleType:
    """Import one of an extra's packages, naming the extra on failure."""
    try:
        return import_module(name)
    except ImportError as error:
        missing = getattr(error, "name", None) or ""
        if missing == name or missing.startswith(name + "."):
            # The package itself is absent; the traceback adds nothing.
            raise ImportError(install_hint(extra)) from None
        raise ImportError(
            f"{name} is installed but failed to import ({error}); "
            f"{install_hint(extra)}"
        ) from error


@contextmanager
def loading(file: str) -> Iterator[None]:
    """Turn a library's load failure into a ValueError naming the file.
    (onnxruntime and tokenizers raise bare Exception subclasses.)"""
    try:
        yield
    except Exception as error:
        raise ValueError(f"{file}: cannot be loaded ({error})") from error


def plain_tokenizer(tokenizer: Any) -> Any:
    """The tokenizer with truncation and padding off, ready to encode.

    tokenizers 0.x edits the Tokenizer in place. tokenizers 1.0 removed
    no_truncation/no_padding and moved encode to the result of compile().
    Both give the same ids.
    """
    if hasattr(tokenizer, "no_truncation"):
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    tokenizer.truncation = None
    tokenizer.padding = None
    return tokenizer.compile()


_SURROGATES = re.compile("[\ud800-\udfff]")


def without_surrogates(text: str) -> str:
    """text with lone surrogates (from surrogateescape decoding) replaced
    by U+FFFD, as a UTF-8 decoder would; tokenizers rejects them."""
    return _SURROGATES.sub("\ufffd", text)


def sigmoid(z: float) -> float:
    """1 / (1 + exp(-z)), without overflow for large negative z."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class LoadOnce(Generic[T]):
    """Values built at most once per process and key, under a lock."""

    def __init__(self) -> None:
        self._values: Dict[str, T] = {}
        self._lock = threading.Lock()

    def get(self, key: str, build: Callable[[], T]) -> T:
        value = self._values.get(key)
        if value is None:
            with self._lock:
                value = self._values.get(key)
                if value is None:
                    value = build()
                    self._values[key] = value
        return value
