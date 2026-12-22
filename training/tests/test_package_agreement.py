"""The training scorers and the package score the same model alike."""

import json
import math
from pathlib import Path

import pytest
from pygarble_training import linear, reference, subword
from pygarble_training.ngram_fast import bucket_matrix

from pygarble.gibberish.neural import Runtime
from pygarble.gibberish.strategies.ngram_classifier import Table
from pygarble.gibberish.strategies.subword_classifier import Model

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
TEXTS = [
    json.loads(line)["text"]
    for line in (ROOT / "training" / "expectations.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
]


def test_ngram_scorers_agree_on_the_shipped_table():
    directory = str(ROOT / "pygarble" / "data")
    table, scorer = Table.from_directory(directory), linear.Scorer(directory)
    assert [scorer.score(t) for t in TEXTS] == [table.score(t) for t in TEXTS]

    # The features the table was fitted on; they also take lone surrogates.
    texts = TEXTS + ["abc \ud800 def"]
    m = scorer.meta
    rows = bucket_matrix(
        texts, m["bits"], m["ngram_min"], m["ngram_max"], m["max_chars"]
    )
    for text, row in zip(texts, rows):
        total = sum(scorer.w[i] for i in row.indices)
        logit = m["bias"] + m["scale"] * total / math.sqrt(row.nnz)
        assert table.logit(text) == pytest.approx(logit, abs=1e-12), text


def test_subword_scorers_agree():
    pytest.importorskip("tokenizers")
    directory = str(FIXTURES / "subword_model")
    model, scorer = Model.from_directory(directory), subword.Scorer(directory)
    assert [scorer.score(t) for t in TEXTS] == [model.score(t) for t in TEXTS]


def test_neural_scorers_agree():
    pytest.importorskip("onnxruntime")
    directory = str(FIXTURES / "neural_bundle")
    runtime, scorer = Runtime(directory), reference.Scorer(directory)
    assert [scorer.score(t) for t in TEXTS] == pytest.approx(
        [runtime.score(t) for t in TEXTS], abs=1e-12
    )
