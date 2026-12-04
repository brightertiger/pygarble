"""
Linear classifier over hashed character n-grams (NB-SVM style).

Multilingual and dependency-free: the text is normalised (NFKC, lower case,
digits to 0, whitespace collapsed), padded with one space each side, and
every character 1- to 5-gram is hashed with CRC-32 into a table of signed
8-bit weights. The score is the logistic of a bias plus the scaled sum of
the weights of the distinct buckets, divided by the square root of their
count.
"""

import hashlib
import json
import math
import os
import sys
import threading
import unicodedata
import zlib
from array import array
from functools import lru_cache
from typing import Any, Callable, Dict, FrozenSet, Optional

from ..analysis import Evidence
from ..preprocessing import TextFeatures
from .base import BaseStrategy

FORMAT = 1
WEIGHTS = "ngram_classifier.bin"
META = "ngram_classifier.json"
DEFAULT_MODEL = "bundled"
_DATA_PACKAGE = "pygarble.data"
# Words (and boundary n-grams) whose buckets are remembered, per table.
# Text repeats words heavily, so most lookups skip hashing altogether.
_CACHE = 1 << 16

_NOT_BUNDLED = (
    "the ngram_classifier table is not bundled with this pygarble yet; "
    f"pass model= a directory holding {WEIGHTS} and {META}"
)


class _DigitsToZero(Dict[int, int]):
    """str.translate table mapping every character with isdigit() to "0",
    filled on demand so it is exact for all of Unicode."""

    def __missing__(self, code: int) -> int:
        value = 48 if chr(code).isdigit() else code
        self[code] = value
        return value


_DIGITS = _DigitsToZero()


def _resource(name: str) -> Any:
    if sys.version_info >= (3, 9):
        from importlib.resources import files

        return files(_DATA_PACKAGE).joinpath(name)
    return None


def _bundled_present() -> bool:
    if sys.version_info >= (3, 9):
        return bool(_resource(WEIGHTS).is_file() and _resource(META).is_file())
    from importlib.resources import is_resource

    return is_resource(_DATA_PACKAGE, WEIGHTS) and is_resource(
        _DATA_PACKAGE, META
    )


def _read_bundled(name: str) -> bytes:
    if sys.version_info >= (3, 9):
        return bytes(_resource(name).read_bytes())
    from importlib.resources import read_binary

    return read_binary(_DATA_PACKAGE, name)


def _integer(meta: Dict[str, Any], key: str) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{META}: {key} must be an integer")
    return value


def _real(meta: Dict[str, Any], key: str) -> float:
    value = meta.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{META}: {key} must be a finite number")
    return float(value)


class Table:
    """A loaded weight table and its scoring parameters."""

    def __init__(self, weights: bytes, meta: Dict[str, Any]) -> None:
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            found = meta.get("format") if isinstance(meta, dict) else None
            raise ValueError(
                f"{META}: format {found!r}; this pygarble reads format "
                f"{FORMAT}"
            )
        bits = _integer(meta, "bits")
        if not 1 <= bits <= 30:
            raise ValueError(f"{META}: bits must be between 1 and 30")
        if len(weights) != 1 << bits:
            raise ValueError(f"{WEIGHTS} must hold 2**bits bytes")
        if hashlib.sha256(weights).hexdigest() != meta.get("sha256"):
            raise ValueError(f"{WEIGHTS} does not match the sha256 in {META}")
        self.bits = bits
        self.ngram_min = _integer(meta, "ngram_min")
        self.ngram_max = _integer(meta, "ngram_max")
        if not 1 <= self.ngram_min <= self.ngram_max:
            raise ValueError(f"{META}: need 1 <= ngram_min <= ngram_max")
        self.max_chars = _integer(meta, "max_chars")
        if self.max_chars < 1:
            raise ValueError(f"{META}: max_chars must be positive")
        self.scale = _real(meta, "scale")
        self.bias = _real(meta, "bias")
        self.meta = meta
        self.weights = array("b", weights)
        mask = (1 << bits) - 1
        crc32 = zlib.crc32
        low, high = self.ngram_min, self.ngram_max

        def word_buckets(word: str) -> FrozenSet[int]:
            padded = " " + word + " "
            size = len(padded)
            return frozenset(
                crc32(padded[i : i + n].encode("utf-8")) & mask
                for n in range(low, high + 1)
                for i in range(size - n + 1)
            )

        def boundary_buckets(window: str, space: int) -> FrozenSet[int]:
            # The n-grams of window with window[space] strictly inside.
            size = len(window)
            return frozenset(
                crc32(window[i : i + n].encode("utf-8")) & mask
                for n in range(max(3, low), high + 1)
                for i in range(max(0, space - n + 2), min(space, size - n + 1))
            )

        self.word_buckets: Callable[[str], FrozenSet[int]] = lru_cache(_CACHE)(
            word_buckets
        )
        self.boundary_buckets: Callable[[str, int], FrozenSet[int]] = (
            lru_cache(_CACHE)(boundary_buckets)
        )

    @classmethod
    def from_directory(cls, path: str) -> "Table":
        try:
            with open(os.path.join(path, WEIGHTS), "rb") as handle:
                weights = handle.read()
            with open(os.path.join(path, META), encoding="utf-8") as handle:
                try:
                    meta = json.load(handle)
                except ValueError as error:
                    raise ValueError(f"{META} is not valid JSON") from error
            return cls(weights, meta)
        except ValueError as error:  # bad JSON or table; name the place
            raise ValueError(f"{path}: {error}") from error

    @classmethod
    def bundled(cls) -> "Table":
        if not _bundled_present():
            raise FileNotFoundError(_NOT_BUNDLED)
        try:
            meta = json.loads(_read_bundled(META).decode("utf-8"))
            return cls(_read_bundled(WEIGHTS), meta)
        except ValueError as error:
            raise ValueError(f"bundled table: {error}") from error

    def logit(self, text: str) -> Optional[float]:
        """z for text, or None when nothing is left after normalising.

        The same buckets as hashing every n-gram of " " + t + " ", found
        faster. An n-gram either lies inside one space-padded word, or has
        a space strictly inside it and so lies within ngram_max - 2
        characters of that space. Both kinds are cached: per word, and per
        window around each word boundary.
        """
        t = unicodedata.normalize("NFKC", text[: self.max_chars]).lower()
        words = t.translate(_DIGITS).split()
        if not words:
            return None
        parts = list(map(self.word_buckets, words))
        reach = self.ngram_max - 2
        if len(words) > 1 and reach > 0:
            t = " " + " ".join(words) + " "
            boundary = self.boundary_buckets
            space = 0
            for word in words[:-1]:
                space += len(word) + 1
                start = space - reach if space > reach else 0
                window = t[start : space + reach + 1]
                parts.append(boundary(window, space - start))
        buckets = set().union(*parts)
        if not buckets:  # only when ngram_min exceeds the padded length
            return None
        total = sum(map(self.weights.__getitem__, buckets))
        return self.bias + self.scale * total / math.sqrt(len(buckets))

    def score(self, text: str) -> float:
        z = self.logit(text)
        return 0.0 if z is None else _sigmoid(z)


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)  # the same value, without overflow for large -z
    return e / (1.0 + e)


_TABLES: Dict[str, Table] = {}
_TABLES_LOCK = threading.Lock()


def load_table(model: str) -> Table:
    """The table for model, read once per process."""
    table = _TABLES.get(model)
    if table is None:
        with _TABLES_LOCK:
            table = _TABLES.get(model)
            if table is None:
                table = (
                    Table.bundled()
                    if model == DEFAULT_MODEL
                    else Table.from_directory(model)
                )
                _TABLES[model] = table
    return table


def _check_model(model: Any) -> str:
    if isinstance(model, os.PathLike):
        model = os.fspath(model)
    if not isinstance(model, str) or not model:
        raise ValueError("model must be 'bundled' or a directory path")
    if model == DEFAULT_MODEL:
        if not _bundled_present():
            raise FileNotFoundError(_NOT_BUNDLED)
        return model
    path = os.path.abspath(os.path.expanduser(model))
    if not all(
        os.path.isfile(os.path.join(path, name)) for name in (WEIGHTS, META)
    ):
        raise ValueError(f"model: no {WEIGHTS} and {META} in {model!r}")
    return path


class NGramClassifierStrategy(BaseStrategy):
    """
    Linear classifier over hashed character n-grams; multilingual.

    Pure standard library. The score is the classifier's calibrated
    probability of gibberish. Learned weights, not rules in this package,
    decide what counts as gibberish.

    Parameters
    ----------
    model : str, optional
        ``"bundled"`` (default) for the table shipped in ``pygarble/data``,
        or a directory holding ``ngram_classifier.bin`` and
        ``ngram_classifier.json``.
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.model: str = _check_model(kwargs.get("model", DEFAULT_MODEL))

    def load(self) -> None:
        """Read the table now instead of on first use."""
        self.table()

    def table(self) -> Table:
        return load_table(self.model)

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = features.scrubbed if self.scrub_allowlist else features.text
        if not text.strip():
            return Evidence(0.0, False, "insufficient_evidence")
        z = self.table().logit(text)
        if z is None:
            return Evidence(0.0, False, "insufficient_text")
        return Evidence(_sigmoid(z), True, "model_score")

    def _predict_proba_impl(self, text: str) -> float:
        return self.table().score(text)
