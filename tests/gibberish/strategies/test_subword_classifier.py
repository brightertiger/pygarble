"""The subword_classifier strategy on the small fixture model.

Tests that run the model skip without the tokenizers package.
tests/fixtures/subword_model/ is written by tools/make_subword_fixture.py.
"""

import bisect
import json
import math
import pickle
import re
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy
from pygarble.cli import main

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "subword_model"
MASH = "asdkjh qwpoeiru zmxncb"
SENTENCE = "The weather is nice today and we are going for a walk."
CYRILLIC_MASH = "фывдлж йцукщз ячсмит"
CYRILLIC_SENTENCE = "Сегодня хорошая погода, и мы идём гулять в парк."
CJK_SENTENCE = "今天天气很好，我们去公园散步。"


def strategy():  # type: ignore[no-untyped-def]
    pytest.importorskip("tokenizers")
    from pygarble.gibberish.strategies.subword_classifier import (
        SubwordClassifierStrategy,
    )

    return SubwordClassifierStrategy(model=str(FIXTURE))


def reference_score(text):
    """The contract, written out without any of the runtime's shortcuts."""
    from tokenizers import Tokenizer

    meta = json.loads((FIXTURE / "subword_classifier.json").read_text())
    raw = (FIXTURE / "subword_classifier.bin").read_bytes()
    tokenizer = Tokenizer.from_file(str(FIXTURE / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):  # tokenizers 1.0 encodes here
        tokenizer = tokenizer.compile()
    p0 = meta["vocab_size"]
    s0 = p0 + 2 ** meta["pair_bits"]
    edges1 = meta["edges_pieces_per_char"]
    edges2 = meta["edges_single_share"]
    count = s0 + len(edges1) + 1 + len(edges2) + 1
    weights = [b - 256 if b > 127 else b for b in raw[:count]]
    single = raw[count:]
    assert len(single) == p0

    text = text[: meta["max_chars"]]
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        return 0.0
    found = set(ids)
    found |= {
        p0
        + (zlib.crc32(struct.pack("<II", a, b)) & (2 ** meta["pair_bits"] - 1))
        for a, b in zip(ids, ids[1:])
    }
    q1 = len(ids) / max(1, len(text.strip()))
    q2 = sum(single[i] for i in ids) / len(ids)
    found |= {
        s0 + bisect.bisect_right(edges1, q1),
        s0 + len(edges1) + 1 + bisect.bisect_right(edges2, q2),
    }
    z = meta["bias"] + meta["scale"] * sum(
        weights[f] for f in found
    ) / math.sqrt(len(found))
    return 1 / (1 + math.exp(-z))


@pytest.mark.parametrize(
    "text",
    [
        SENTENCE,
        CYRILLIC_SENTENCE,
        CJK_SENTENCE,
        "",
        (SENTENCE + " " + CYRILLIC_MASH + " ") * 40,
    ],
    ids=["latin", "cyrillic", "cjk", "empty", "long"],
)
def test_scores_follow_the_contract(text):
    model = strategy()
    assert model.predict_proba(text) == pytest.approx(
        reference_score(text), abs=1e-12
    )


def test_fixture_model_end_to_end(capsys):
    model = strategy()
    texts = [MASH, SENTENCE, CYRILLIC_MASH, CYRILLIC_SENTENCE, CJK_SENTENCE]
    expected = [True, False, True, False, False]
    assert [model.predict(text) for text in texts] == expected

    ensemble = EnsembleDetector(
        strategies=[Strategy.SUBWORD_CLASSIFIER], model=str(FIXTURE)
    )
    assert ensemble.predict(texts) == expected

    argv = ["check", "--strategy", "subword_classifier", "--model"]
    args = [arg for text in texts for arg in ("-t", text)]
    assert main(argv + [str(FIXTURE)] + args) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{'garbled' if flag else 'clean'}\t{text}"
        for text, flag in zip(texts, expected)
    ]


def test_pickle_round_trip_and_threads_give_the_same_scores():
    strategy()
    detector = GarbleDetector(Strategy.SUBWORD_CLASSIFIER, model=str(FIXTURE))
    texts = [MASH, SENTENCE, CYRILLIC_MASH, CJK_SENTENCE]
    expected = detector.predict_proba(texts)
    clone = pickle.loads(pickle.dumps(detector))
    assert clone.predict_proba(texts) == expected
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(clone.score, texts * 8))
    assert results == expected * 8


def test_missing_tokenizers_is_reported(monkeypatch):
    from pygarble.gibberish.strategies.subword_classifier import (
        SubwordClassifierStrategy,
    )

    monkeypatch.setitem(sys.modules, "tokenizers", None)
    hint = re.escape("pip install 'pygarble[multilingual]'")
    with pytest.raises(ImportError, match=hint):
        SubwordClassifierStrategy(model=str(FIXTURE))


def test_default_model_is_not_bundled_yet():
    strategy()
    with pytest.raises(FileNotFoundError, match="not bundled"):
        GarbleDetector(Strategy.SUBWORD_CLASSIFIER)
