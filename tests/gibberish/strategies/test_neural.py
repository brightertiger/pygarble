"""The optional neural strategy, run on the tiny fixture bundle.

Tests that run the model skip when the ``neural`` extra is not installed.
tests/fixtures/neural_bundle/ is written by tools/make_neural_fixture.py.
"""

import os
import pickle
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pygarble import EnsembleDetector, Strategy
from pygarble.cli import main
from pygarble.gibberish.neural import EXTRA_MODULES

FIXTURE = str(Path(__file__).resolve().parents[2] / "fixtures/neural_bundle")
MASH = "asdkjh qwpoeiru zmxncb"
SENTENCE = "The weather is nice today and we are going for a walk."
CYRILLIC_MASH = "фывдлж йцукщз ячсмит"
CYRILLIC_SENTENCE = "Сегодня хорошая погода, и мы идём гулять в парк."


def neural_strategy(model: str = FIXTURE):  # type: ignore[no-untyped-def]
    for name in EXTRA_MODULES:
        pytest.importorskip(name)
    from pygarble.gibberish.strategies.neural import NeuralStrategy

    return NeuralStrategy(model=model)


def test_fixture_bundle_end_to_end(capsys):
    strategy = neural_strategy()
    texts = [MASH, SENTENCE, CYRILLIC_MASH, CYRILLIC_SENTENCE]
    expected = [True, False, True, False]
    assert [strategy.predict(text) for text in texts] == expected

    ensemble = EnsembleDetector(strategies=[Strategy.NEURAL], model=FIXTURE)
    assert ensemble.predict(texts) == expected

    argv = ["check", "--strategy", "neural", "--model", FIXTURE]
    code = main(argv + [arg for text in texts for arg in ("-t", text)])
    out = capsys.readouterr().out
    assert code == 1
    assert out.splitlines() == [
        f"{'garbled' if flag else 'clean'}\t{text}"
        for text, flag in zip(texts, expected)
    ]


def test_scoring_follows_the_contract(monkeypatch):
    strategy = neural_strategy()
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    meta = strategy.runtime().meta
    text = " ".join([SENTENCE, MASH] * 12)
    tokenizer = Tokenizer.from_file(os.path.join(FIXTURE, "tokenizer.json"))
    if hasattr(tokenizer, "compile"):  # tokenizers 1.0 encodes here
        tokenizer = tokenizer.compile()
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    width = meta["max_length"] - 2
    assert len(ids) > width
    session = ort.InferenceSession(
        os.path.join(FIXTURE, "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    expected = []
    for start in (0, (len(ids) - width) // 2, len(ids) - width):
        window = [meta["cls_id"]] + ids[start : start + width]
        window = np.array([window + [meta["sep_id"]]], dtype=np.int64)
        feeds = {"input_ids": window, "attention_mask": np.ones_like(window)}
        logits = session.run(None, feeds)[0][0] / meta["temperature"]
        expected.append(float(np.exp(logits[1]) / np.exp(logits).sum()))
    assert strategy.predict_proba(text) == pytest.approx(
        sum(expected) / 3, abs=1e-6
    )

    # No pieces: score 0.0 without touching the session.
    runtime = strategy.runtime()
    monkeypatch.setattr(runtime, "pieces", lambda text: [])
    monkeypatch.setattr(runtime, "_session", None)
    assert strategy.predict_proba("anything") == 0.0


def test_pickle_round_trip_and_threads_give_the_same_scores():
    strategy = neural_strategy()
    texts = [MASH, SENTENCE, "qwerty uiop " * 100]
    expected = [strategy.predict_proba(text) for text in texts]

    detector = EnsembleDetector(
        strategies=[Strategy.NEURAL, Strategy.WORD_LOOKUP], model=FIXTURE
    )
    scores = detector.predict_proba(texts)
    assert pickle.loads(pickle.dumps(detector)).predict_proba(texts) == scores

    # Pickled after its session was built; rebuilt once, shared by threads.
    clone = pickle.loads(pickle.dumps(strategy))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(clone.predict_proba, texts * 8))
    assert results == expected * 8


def test_bad_bundles_are_reported_as_usage_errors(tmp_path, capsys):
    neural_strategy()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("model.onnx", "pygarble_neural.json"):
        (bundle / name).write_bytes((Path(FIXTURE) / name).read_bytes())
    argv = ["score", "--strategy", "neural", "--model", str(bundle)]
    assert main(argv + ["-t", MASH]) == 2
    assert "lacks tokenizer.json" in capsys.readouterr().err

    (bundle / "tokenizer.json").write_text("{", encoding="utf-8")
    assert main(argv + ["-t", MASH]) == 2
    err = capsys.readouterr().err
    assert "tokenizer.json: cannot be loaded" in err


def test_missing_extra_is_reported_on_construction(monkeypatch):
    from pygarble.gibberish.strategies.neural import NeuralStrategy

    for name in EXTRA_MODULES:
        monkeypatch.setitem(sys.modules, name, None)
    hint = re.escape("pip install 'pygarble[neural]'")
    with pytest.raises(ImportError, match=hint):
        NeuralStrategy(model=FIXTURE)


def test_import_and_default_detector_load_no_neural_packages():
    code = f"""
import sys
import pygarble
detector = pygarble.EnsembleDetector()
assert detector.predict("qxzjkwpv bnmqwer")
loaded = [n for n in {EXTRA_MODULES!r} if sys.modules.get(n) is not None]
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not os.environ.get("PYGARBLE_NEURAL_BUNDLE"),
    reason="set PYGARBLE_NEURAL_BUNDLE to a real bundle directory",
)
def test_real_bundle_from_environment():
    strategy = neural_strategy(os.environ["PYGARBLE_NEURAL_BUNDLE"])
    clean = "Please send me the report before the meeting on Friday."
    assert strategy.predict_proba(clean) < 0.5
    assert strategy.predict_proba("sdfkj qwpeoi zxmcnv lkjhas") >= 0.5
