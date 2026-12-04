"""
Neural gibberish strategy: a small transformer served with ONNX Runtime.

Optional: needs ``pip install 'pygarble[neural]'`` (Python 3.9 or newer).
The model bundle is downloaded from the Hugging Face Hub on first use and
cached, or read from a local bundle directory.
"""

import threading
from typing import Any, Dict, Optional

from ...validation import positive_int
from ..analysis import Evidence
from ..neural import (
    DEFAULT_MODEL,
    Runtime,
    check_cache_dir,
    check_model,
    require_extra,
    resolve,
)
from ..preprocessing import TextFeatures
from .base import BaseStrategy

MAX_THREADS = 256


class NeuralStrategy(BaseStrategy):
    """
    Gibberish probability from a multilingual transformer (optional extra).

    The text is tokenized and scored in up to three windows of the model's
    length limit (start, middle and end); the score is the mean
    temperature-scaled probability of the gibberish class. Unlike the
    other strategies it is a learned model, so its behaviour comes from its
    training data, not from rules in this package.

    Parameters
    ----------
    model : str, optional
        A registered model name (``"minilm"``, the default) or the path of
        a bundle directory holding ``model.onnx``, ``tokenizer.json`` and
        ``pygarble_neural.json``.

    cache_dir : str, optional
        Where registered models are downloaded and cached. Default: the
        Hugging Face cache (``HF_HOME`` / ``HF_HUB_CACHE``).

    threads : int, optional
        ONNX Runtime intra-op threads, 1 to 256. Default is 1.

    Examples
    --------
    >>> from pygarble import GarbleDetector, Strategy
    >>> detector = GarbleDetector(Strategy.NEURAL)  # doctest: +SKIP
    >>> detector.predict("asdkjh qwpoeiru zmxncb")  # doctest: +SKIP
    True
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.model: str = check_model(kwargs.get("model", DEFAULT_MODEL))
        self.cache_dir: Optional[str] = check_cache_dir(
            kwargs.get("cache_dir")
        )
        self.threads: int = positive_int("threads", kwargs.get("threads", 1))
        if self.threads > MAX_THREADS:
            raise ValueError(f"threads must be at most {MAX_THREADS}")
        require_extra()
        self._lock = threading.Lock()
        self._runtime: Optional[Runtime] = None

    def load(self) -> None:
        """Open the model now instead of on first use; load errors are
        OSError (download) or ValueError (bundle files)."""
        self.runtime()

    def model_version(self) -> str:
        """ "neural-", the bundle's name and version (opens the model if it
        is not open yet)."""
        meta = self.runtime().meta
        return (
            f"neural-{meta.get('name', 'bundle')}-{meta.get('version', '0')}"
        )

    def runtime(self) -> Runtime:
        """The opened bundle, built (and downloaded) on first use."""
        runtime = self._runtime
        if runtime is None:
            with self._lock:
                runtime = self._runtime
                if runtime is None:
                    path = resolve(self.model, self.cache_dir)
                    runtime = Runtime(path, self.threads)
                    self._runtime = runtime
        return runtime

    def __getstate__(self) -> Dict[str, Any]:
        # The session and lock do not pickle; both are rebuilt lazily.
        state = dict(self.__dict__)
        state["_lock"] = None
        state["_runtime"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._runtime = None

    def _evaluate_features(self, features: TextFeatures) -> Evidence:
        text = features.scrubbed if self.scrub_allowlist else features.text
        if not text.strip():
            return Evidence(0.0, False, "insufficient_evidence")
        values = self.runtime().probabilities(text)
        if not values:
            return Evidence(0.0, False, "insufficient_text")
        return Evidence(sum(values) / len(values), True, "model_score")

    def _predict_proba_impl(self, text: str) -> float:
        return self.runtime().score(text)
