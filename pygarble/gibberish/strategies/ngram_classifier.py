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
import re
import unicodedata
import zlib
from array import array
from functools import lru_cache
from importlib.resources import files
from typing import Any, Callable, Dict, FrozenSet, Optional

from ..analysis import Evidence
from ..learned import LoadOnce, sigmoid
from ..pieces import is_identifier
from ..preprocessing import TextFeatures
from .base import BaseStrategy

FORMAT = 1
WEIGHTS = "ngram_classifier.bin"
META = "ngram_classifier.json"
DEFAULT_MODEL = "bundled"
_DATA_PACKAGE = "pygarble.data"
# Words whose buckets are remembered, per table. Text repeats common words
# heavily; a few thousand entries catch most of the reuse. Longer words
# (text without spaces, base64) rarely repeat and their bucket sets are
# large, so they are never kept.
_CACHE = 4096
_CACHE_MAX_CHARS = 32
# The bytes every n-gram is hashed as; surrogatepass keeps lone surrogates
# (possible in Python strings) hashable, as in the training featuriser.
_ENCODING = ("utf-8", "surrogatepass")
# In short text a single character holds much of the evidence, so the text is
# also read with small edits made to it, and the readings are averaged.
_EDGE_PUNCTUATION = re.compile(r"^[^\w]+|[^\w]+$")
_EDGE_CHARS = 60
_LEAVE_ONE_OUT_CHARS = 10


class _DigitsToZero(Dict[int, int]):
    """str.translate table mapping every character with isdigit() to "0",
    filled on demand so it is exact for all of Unicode."""

    def __missing__(self, code: int) -> int:
        value = 48 if chr(code).isdigit() else code
        self[code] = value
        return value


_DIGITS = _DigitsToZero()


def _read_bundled(name: str) -> bytes:
    return files(_DATA_PACKAGE).joinpath(name).read_bytes()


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
                crc32(padded[i : i + n].encode(*_ENCODING)) & mask
                for n in range(low, high + 1)
                for i in range(size - n + 1)
            )

        cached = lru_cache(_CACHE)(word_buckets)

        def buckets(word: str) -> FrozenSet[int]:
            if len(word) > _CACHE_MAX_CHARS:
                return word_buckets(word)
            return cached(word)

        self.word_buckets: Callable[[str], FrozenSet[int]] = buckets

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
        characters of that space. Short words are cached; boundary
        n-grams are hashed each time.
        """
        t = unicodedata.normalize("NFKC", text[: self.max_chars]).lower()
        words = t.translate(_DIGITS).split()
        if not words:
            return None
        buckets = set().union(*map(self.word_buckets, words))
        low = max(3, self.ngram_min)  # shorter n-grams cannot span a space
        high = self.ngram_max
        if len(words) > 1 and high >= low:
            t = " " + " ".join(words) + " "
            mask = len(self.weights) - 1
            crc32 = zlib.crc32
            size = len(t)
            space = 0
            for word in words[:-1]:
                space += len(word) + 1
                # The n-grams with t[space] strictly inside.
                for n in range(low, high + 1):
                    for i in range(
                        max(0, space - n + 2), min(space, size - n + 1)
                    ):
                        gram = t[i : i + n].encode(*_ENCODING)
                        buckets.add(crc32(gram) & mask)
        if not buckets:  # only when ngram_min exceeds the padded length
            return None
        total = sum(map(self.weights.__getitem__, buckets))
        return self.bias + self.scale * total / math.sqrt(len(buckets))

    def score(self, text: str) -> float:
        z = self.logit(text)
        return 0.0 if z is None else sigmoid(z)


_TABLES: LoadOnce[Table] = LoadOnce()


def load_table(model: str) -> Table:
    """The table for model, read once per process."""
    if model == DEFAULT_MODEL:
        return _TABLES.get(model, Table.bundled)
    return _TABLES.get(model, lambda: Table.from_directory(model))


def _check_model(model: Any) -> str:
    if isinstance(model, os.PathLike):
        model = os.fspath(model)
    if not isinstance(model, str) or not model:
        raise ValueError("model must be 'bundled' or a directory path")
    if model == DEFAULT_MODEL:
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
    decide what counts as gibberish. Identifiers such as URLs and hashes are
    left out when the text has anything else.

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

    def model_version(self) -> str:
        """ "ngram-classifier-" and the first 8 hex digits of the table's
        sha256 (reads the table if it is not loaded yet)."""
        return "ngram-classifier-" + str(self.table().meta["sha256"])[:8]

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = self._subject(features)
        if not text.strip():
            return Evidence(0.0, False, "insufficient_evidence")
        z = self._logit(text)
        if z is None:
            return Evidence(0.0, False, "insufficient_text")
        return Evidence(sigmoid(z), True, "model_score")

    def _logit(self, text: str) -> Optional[float]:
        logit = self.table().logit
        words = " ".join(w for w in text.split() if not is_identifier(w))
        if any(char.isalnum() for char in words):
            text = words
        z = logit(text)
        if z is None:
            return None
        bare = _EDGE_PUNCTUATION.sub("", text)
        if bare and bare != text and len(text) <= _EDGE_CHARS:
            other = logit(bare)
            z = z if other is None else (z + other) / 2
        size = len(bare)
        if not 2 <= size <= _LEAVE_ONE_OUT_CHARS:
            return z
        shorter = (logit(bare[:i] + bare[i + 1 :]) for i in range(size))
        left = [value for value in shorter if value is not None]
        if not left:
            return z
        trust = 0.5 * (1 - (size - 2) / _LEAVE_ONE_OUT_CHARS)
        return (1 - trust) * z + trust * math.fsum(left) / len(left)

    def _predict_proba_impl(self, text: str) -> float:
        z = self._logit(text)
        return 0.0 if z is None else sigmoid(z)
