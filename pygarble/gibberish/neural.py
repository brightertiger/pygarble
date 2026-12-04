"""Model bundles and scoring for the optional ``neural`` strategy.

A bundle (format 1) is a directory holding ``model.onnx``,
``tokenizer.json`` and ``pygarble_neural.json``. It is either a local
directory or a registered name in :data:`MODELS`, which huggingface_hub
downloads once and caches. Scoring follows the bundle contract exactly:
truncate to ``max_chars``, tokenize without special tokens, cut one window
or three (start, middle, end) of ``max_length - 2`` pieces, wrap each in
``cls_id``/``sep_id``, run each window alone, and average the
temperature-scaled gibberish probabilities.

Nothing here imports onnxruntime, tokenizers, huggingface_hub or numpy at
module import time; they load when a bundle is first opened.
"""

import json
import os
import re
import sys
from contextlib import contextmanager
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

FORMAT = 1
FILES = ["model.onnx", "tokenizer.json", "pygarble_neural.json"]
META = "pygarble_neural.json"
EXTRA = "neural"
EXTRA_MODULES = ("onnxruntime", "tokenizers", "huggingface_hub", "numpy")

DEFAULT_MODEL = "minilm"
# The Hub commit the minilm name is pinned to (model version 1.0.0), so an
# installed pygarble always runs the same weights.
MINILM_REVISION: Optional[str] = "c09374446a9385f0b7c6d8f0aa6068c44c6291cb"

# Model name -> (Hugging Face Hub repository, pinned revision).
MODELS: Dict[str, Tuple[str, Optional[str]]] = {
    "minilm": ("brightertiger/pygarble-minilm", MINILM_REVISION),
}

PathLike = Union[str, "os.PathLike[str]"]


def _hint() -> str:
    return f"this strategy requires pip install 'pygarble[{EXTRA}]'"


def require_extra() -> None:
    """Raise ImportError, naming the extra, when it cannot be installed or
    is not installed. Locates the packages without importing them."""
    if sys.version_info < (3, 9):
        raise ImportError(
            f"this strategy requires Python 3.9 or newer and pip install "
            f"'pygarble[{EXTRA}]'"
        )
    if any(find_spec(name) is None for name in EXTRA_MODULES):
        raise ImportError(_hint())


def _module(name: str) -> ModuleType:
    """Import one of the extra's packages, naming the extra on failure."""
    try:
        return import_module(name)
    except ImportError as error:
        missing = getattr(error, "name", None) or ""
        if missing == name or missing.startswith(name + "."):
            # The package itself is absent; the traceback adds nothing.
            raise ImportError(_hint()) from None
        raise ImportError(
            f"{name} is installed but failed to import ({error}); {_hint()}"
        ) from error


def check_model(model: Any) -> str:
    """A registered model name or an existing bundle directory."""
    if isinstance(model, os.PathLike):
        model = os.fspath(model)
    if not isinstance(model, str) or not model:
        raise ValueError(
            "model must be a registered model name or a bundle directory"
        )
    if model in MODELS:
        return model
    path = os.path.expanduser(model)
    if os.path.isdir(path):
        missing = [
            f for f in FILES if not os.path.isfile(os.path.join(path, f))
        ]
        if missing:
            raise ValueError(
                f"model: the bundle directory {model!r} lacks "
                f"{', '.join(missing)}"
            )
        return model
    raise ValueError(
        f"model must be one of {', '.join(sorted(MODELS))} or a bundle "
        f"directory; no directory at {model!r}"
    )


def check_cache_dir(cache_dir: Any) -> Optional[str]:
    if cache_dir is None:
        return None
    if isinstance(cache_dir, os.PathLike):
        cache_dir = os.fspath(cache_dir)
    if not isinstance(cache_dir, str) or not cache_dir:
        raise ValueError("cache_dir must be a directory path or None")
    return cache_dir


def _complete(path: str) -> bool:
    return all(os.path.isfile(os.path.join(path, name)) for name in FILES)


def resolve(model: PathLike, cache_dir: Optional[PathLike] = None) -> str:
    """Local directory of ``model``: a bundle directory as given, or the
    cached (downloading if needed) snapshot of a registered model."""
    name = check_model(model)
    cache = check_cache_dir(cache_dir)
    if name not in MODELS:
        return os.path.expanduser(name)
    repo, revision = MODELS[name]
    hub = _module("huggingface_hub")
    options: Dict[str, Any] = {
        "revision": revision,
        "cache_dir": cache,
        "allow_patterns": FILES,
    }
    try:
        # A complete cached snapshot needs no network.
        path = hub.snapshot_download(repo, local_files_only=True, **options)
        if _complete(path):
            return str(path)
    except OSError:  # not cached yet (LocalEntryNotFoundError)
        pass
    try:
        path = hub.snapshot_download(repo, **options)
    except Exception as error:  # offline, not found, HTTP or disk errors
        raise OSError(
            f"could not download the {name!r} model from the Hugging Face "
            f"Hub ({repo} at revision {revision}); give a bundle directory "
            f"as the model to run without the Hub. Cause: {error}"
        ) from error
    if not _complete(path):
        raise OSError(f"the downloaded {name!r} model at {path} is incomplete")
    return str(path)


def download(
    model: PathLike = DEFAULT_MODEL, cache_dir: Optional[PathLike] = None
) -> str:
    """Fetch a registered model into the cache (or check a bundle
    directory) and return the bundle directory, for offline images."""
    path = resolve(model, cache_dir)
    read_meta(path)
    return path


def read_meta(path: str) -> Dict[str, Any]:
    """The bundle's metadata, after checking its format number."""
    file = os.path.join(path, META)
    try:
        with open(file, encoding="utf-8") as handle:
            meta = json.load(handle)
    except ValueError as error:  # JSON or UTF-8 decoding
        raise ValueError(f"{file}: not valid JSON ({error})") from error
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        found = meta.get("format") if isinstance(meta, dict) else None
        raise ValueError(
            f"{path}: bundle format {found!r}; this pygarble reads format "
            f"{FORMAT}. Upgrade pygarble or use a matching bundle"
        )
    for key in ("max_length", "cls_id", "sep_id", "max_chars"):
        value = meta.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path}: {META} needs an integer {key}")
    if meta["max_length"] < 3 or meta["max_chars"] < 1:
        raise ValueError(f"{path}: {META} has an unusable length limit")
    temperature = meta.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not temperature > 0
    ):
        raise ValueError(f"{path}: {META} needs a positive temperature")
    return meta


_SURROGATES = re.compile("[\ud800-\udfff]")


def windows(pieces: List[int], width: int) -> List[Tuple[int, int]]:
    """(start, end) of each window: one, or start, middle and end."""
    if len(pieces) <= width:
        return [(0, len(pieces))]
    starts = (0, (len(pieces) - width) // 2, len(pieces) - width)
    return [(start, start + width) for start in starts]


@contextmanager
def _loading(file: str) -> Iterator[None]:
    """Turn a library's load failure into a ValueError naming the file.
    (onnxruntime and tokenizers raise bare Exception subclasses.)"""
    try:
        yield
    except Exception as error:
        raise ValueError(f"{file}: cannot be loaded ({error})") from error


class Runtime:
    """An opened bundle: ONNX Runtime session, tokenizer and metadata.

    ``run`` is safe to call from several threads: onnxruntime sessions and
    tokenizers allow concurrent calls, and nothing here mutates state.
    """

    def __init__(self, path: str, threads: int = 1) -> None:
        ort = _module("onnxruntime")
        tokenizers = _module("tokenizers")
        self._np = _module("numpy")
        self.path = path
        self.meta = read_meta(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        model = os.path.join(path, "model.onnx")
        with _loading(model):
            self._session = ort.InferenceSession(
                model, options, providers=["CPUExecutionProvider"]
            )
        tokenizer = os.path.join(path, "tokenizer.json")
        with _loading(tokenizer):
            self._tokenizer = tokenizers.Tokenizer.from_file(tokenizer)
        # The contract forbids baked-in truncation or padding; make sure.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def pieces(self, text: str) -> List[int]:
        # tokenizers rejects lone surrogates (from surrogateescape decoding);
        # they become U+FFFD, as a UTF-8 decoder would make them.
        text = _SURROGATES.sub("\ufffd", text[: self.meta["max_chars"]])
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return list(encoding.ids)

    def probabilities(self, text: str) -> List[float]:
        """Gibberish probability of each window; empty for zero pieces."""
        np = self._np
        meta = self.meta
        pieces = self.pieces(text)
        if not pieces:
            return []
        out = []
        for start, end in windows(pieces, meta["max_length"] - 2):
            ids = [meta["cls_id"]] + pieces[start:end] + [meta["sep_id"]]
            # One window per run: with dynamic int8 quantisation a result
            # depends on what else shares the batch.
            input_ids = np.asarray([ids], dtype=np.int64)
            (logits,) = self._session.run(
                ["logits"],
                {
                    "input_ids": input_ids,
                    "attention_mask": np.ones_like(input_ids),
                },
            )
            scaled = np.asarray(logits[0], dtype=np.float64) / float(
                meta["temperature"]
            )
            scaled -= scaled.max()
            weights = np.exp(scaled)
            out.append(float(weights[1] / weights.sum()))
        return out

    def score(self, text: str) -> float:
        """Mean window probability; 0.0 when the text has no pieces."""
        values = self.probabilities(text)
        return sum(values) / len(values) if values else 0.0
