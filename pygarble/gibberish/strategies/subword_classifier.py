"""
Linear classifier over pretrained multilingual subword pieces.

Needs only the ``tokenizers`` package (``pip install
'pygarble[multilingual]'``, Python 3.9 or newer). The text is tokenized with
a pretrained multilingual tokenizer shipped in ``pygarble/data/subword/``;
the features are the distinct piece ids, hashed adjacent-id pairs and two
binned shape measures (pieces per character, share of one-character
pieces). The score is the logistic of a bias plus the scaled sum of their
signed 8-bit weights, divided by the square root of the feature count.
"""

import bisect
import hashlib
import json
import math
import os
import struct
import sys
import zlib
from array import array
from typing import Any, Dict, List, Optional, Set

from ..analysis import Evidence
from ..learned import (
    LoadOnce,
    import_package,
    install_hint,
    loading,
    require_packages,
    sigmoid,
    without_surrogates,
)
from ..preprocessing import TextFeatures
from .base import BaseStrategy

FORMAT = 1
EXTRA = "multilingual"
TOKENIZER = "tokenizer.json"
WEIGHTS = "subword_classifier.bin"
META = "subword_classifier.json"
FILES = (TOKENIZER, WEIGHTS, META)
DEFAULT_MODEL = "bundled"
BUNDLED_DIR = "subword"  # inside the pygarble.data package

_NOT_BUNDLED = (
    "the subword_classifier model is not bundled with this pygarble yet; "
    f"pass model= a directory holding {', '.join(FILES)}"
)


def _bundled(name: str) -> Any:
    if sys.version_info >= (3, 9):
        from importlib.resources import files

        return files("pygarble.data").joinpath(BUNDLED_DIR).joinpath(name)
    raise ImportError(install_hint(EXTRA))  # the extra needs Python 3.9


def _bundled_present() -> bool:
    return all(_bundled(name).is_file() for name in FILES)


def _integer(meta: Dict[str, Any], key: str, low: int = 0) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{META}: {key} must be an integer >= {low}")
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


def _edges(meta: Dict[str, Any], key: str) -> List[float]:
    value = meta.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{META}: {key} must be a list of numbers")
    edges = [_real({key: v}, key) for v in value]
    if edges != sorted(edges):
        raise ValueError(f"{META}: {key} must be ascending")
    return edges


class Model:
    """A loaded tokenizer, weight table and scoring parameters."""

    def __init__(
        self, tokenizer_json: bytes, weights: bytes, meta: Dict[str, Any]
    ) -> None:
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            found = meta.get("format") if isinstance(meta, dict) else None
            raise ValueError(
                f"{META}: format {found!r}; this pygarble reads format "
                f"{FORMAT}"
            )
        hashes = meta.get("sha256")
        if not isinstance(hashes, dict) or any(
            hashlib.sha256(data).hexdigest() != hashes.get(name)
            for name, data in ((TOKENIZER, tokenizer_json), (WEIGHTS, weights))
        ):
            raise ValueError(f"{META}: sha256 does not match the files")
        self.vocab_size = _integer(meta, "vocab_size", 1)
        self.pair_bits = _integer(meta, "pair_bits")
        if self.pair_bits > 30:
            raise ValueError(f"{META}: pair_bits must be at most 30")
        shape = meta.get("shape")
        if not isinstance(shape, bool):
            raise ValueError(f"{META}: shape must be true or false")
        self.shape = shape
        self.edges_pieces = _edges(meta, "edges_pieces_per_char")
        self.edges_single = _edges(meta, "edges_single_share")
        self.max_chars = _integer(meta, "max_chars", 1)
        self.scale = _real(meta, "scale")
        self.bias = _real(meta, "bias")
        self.meta = meta
        # Feature offsets, exactly as the contract writes them.
        self.pair_mask = (1 << self.pair_bits) - 1
        self.shape_offset = self.vocab_size + (1 << self.pair_bits)
        self.single_offset = self.shape_offset + len(self.edges_pieces) + 1
        size = self.shape_offset + (
            len(self.edges_pieces) + len(self.edges_single) + 2
            if self.shape
            else 0
        )
        if len(weights) != size + self.vocab_size:
            raise ValueError(
                f"{WEIGHTS} must hold {size} weights and {self.vocab_size} "
                "single-character flags"
            )
        self.weights = array("b", weights[:size])
        self.single = weights[size:]
        tokenizers = import_package("tokenizers", EXTRA)
        with loading(TOKENIZER):
            self.tokenizer = tokenizers.Tokenizer.from_str(
                tokenizer_json.decode("utf-8")
            )
        # The contract forbids baked-in truncation or padding; make sure.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        if self.tokenizer.get_vocab_size() > self.vocab_size:
            raise ValueError(f"{TOKENIZER} has more pieces than vocab_size")

    @classmethod
    def from_directory(cls, path: str) -> "Model":
        def read(name: str) -> bytes:
            with open(os.path.join(path, name), "rb") as handle:
                return handle.read()

        try:
            try:
                meta = json.loads(read(META))
            except ValueError as error:
                raise ValueError(f"{META} is not valid JSON") from error
            return cls(read(TOKENIZER), read(WEIGHTS), meta)
        except ValueError as error:  # bad JSON, files or tokenizer
            raise ValueError(f"{path}: {error}") from error

    @classmethod
    def bundled(cls) -> "Model":
        if not _bundled_present():
            raise FileNotFoundError(_NOT_BUNDLED)
        tokenizer, weights, meta = (
            bytes(_bundled(name).read_bytes()) for name in FILES
        )
        try:
            return cls(tokenizer, weights, json.loads(meta))
        except ValueError as error:
            raise ValueError(f"bundled model: {error}") from error

    def features(self, text: str) -> Optional[Set[int]]:
        """The distinct feature indices of text; None for zero pieces."""
        text = without_surrogates(text[: self.max_chars])
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            return None
        found = set(ids)
        if self.pair_bits:
            base, mask, crc32, pack = (
                self.vocab_size,
                self.pair_mask,
                zlib.crc32,
                struct.pack,
            )
            found.update(
                [
                    base + (crc32(pack("<II", a, b)) & mask)
                    for a, b in zip(ids, ids[1:])
                ]
            )
        if self.shape:
            n_chars = max(1, len(text.strip()))
            pieces_per_char = len(ids) / n_chars
            single = self.single
            single_share = sum([single[i] for i in ids]) / len(ids)
            found.add(
                self.shape_offset
                + bisect.bisect_right(self.edges_pieces, pieces_per_char)
            )
            found.add(
                self.single_offset
                + bisect.bisect_right(self.edges_single, single_share)
            )
        return found

    def logit(self, text: str) -> Optional[float]:
        found = self.features(text)
        if found is None:
            return None
        total = sum(map(self.weights.__getitem__, found))
        return self.bias + self.scale * total / math.sqrt(len(found))

    def score(self, text: str) -> float:
        z = self.logit(text)
        return 0.0 if z is None else sigmoid(z)


_MODELS: LoadOnce[Model] = LoadOnce()


def load_model(model: str) -> Model:
    """The model for model, read once per process."""
    if model == DEFAULT_MODEL:
        return _MODELS.get(model, Model.bundled)
    return _MODELS.get(model, lambda: Model.from_directory(model))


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
    if not all(os.path.isfile(os.path.join(path, name)) for name in FILES):
        raise ValueError(f"model: no {', '.join(FILES)} in {model!r}")
    return path


class SubwordClassifierStrategy(BaseStrategy):
    """
    Linear classifier over multilingual subword pieces (needs tokenizers).

    The score is the classifier's calibrated probability of gibberish.
    Learned weights, not rules in this package, decide what counts as
    gibberish. The tokenizer and weights ship inside the package, so no
    download happens.

    Parameters
    ----------
    model : str, optional
        ``"bundled"`` (default) for the model in ``pygarble/data/subword``,
        or a directory holding ``tokenizer.json``,
        ``subword_classifier.bin`` and ``subword_classifier.json``.
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        require_packages(EXTRA, ("tokenizers",))
        self.model: str = _check_model(kwargs.get("model", DEFAULT_MODEL))

    def load(self) -> None:
        """Read the model now instead of on first use."""
        self.loaded()

    def loaded(self) -> Model:
        return load_model(self.model)

    def model_version(self) -> str:
        """ "subword-classifier-" and the first 8 hex digits of the weights'
        sha256 (reads the model if it is not loaded yet)."""
        digest = str(self.loaded().meta["sha256"][WEIGHTS])
        return "subword-classifier-" + digest[:8]

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = features.scrubbed if self.scrub_allowlist else features.text
        if not text.strip():
            return Evidence(0.0, False, "insufficient_evidence")
        z = self.loaded().logit(text)
        if z is None:
            return Evidence(0.0, False, "insufficient_text")
        return Evidence(sigmoid(z), True, "model_score")

    def _predict_proba_impl(self, text: str) -> float:
        return self.loaded().score(text)
