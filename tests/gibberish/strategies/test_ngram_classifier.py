"""The ngram_classifier strategy on the small fixture table.

tests/fixtures/ngram_table/ is written by tools/make_ngram_fixture.py.
"""

import json
import math
import pickle
import unicodedata
import zlib
from pathlib import Path

import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy
from pygarble.cli import main
from pygarble.gibberish.strategies.ngram_classifier import (
    NGramClassifierStrategy,
)

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "ngram_table"
MASH = "asdkjh qwpoeiru zmxncb"
SENTENCE = "The weather is nice today and we are going for a walk."
CYRILLIC_MASH = "фывдлж йцукщз ячсмит"
CYRILLIC_SENTENCE = "Сегодня хорошая погода, и мы идём гулять в парк."


def reference_score(text):
    """The contract, written out without any of the runtime's shortcuts."""
    meta = json.loads((FIXTURE / "ngram_classifier.json").read_text())
    raw = (FIXTURE / "ngram_classifier.bin").read_bytes()
    weights = [b - 256 if b > 127 else b for b in raw]
    t = text[: meta["max_chars"]]
    t = unicodedata.normalize("NFKC", t).lower()
    t = "".join("0" if c.isdigit() else c for c in t)
    t = " ".join(t.split())
    if not t:
        return 0.0
    t = " " + t + " "
    found = {
        zlib.crc32(t[i : i + n].encode("utf-8")) & (2 ** meta["bits"] - 1)
        for n in range(meta["ngram_min"], meta["ngram_max"] + 1)
        for i in range(len(t) - n + 1)
    }
    z = meta["bias"] + meta["scale"] * sum(
        weights[h] for h in found
    ) / math.sqrt(len(found))
    return 1 / (1 + math.exp(-z))


@pytest.mark.parametrize(
    "text",
    [
        SENTENCE,
        "Ünïcödé Straße, ﬁne café",
        CYRILLIC_SENTENCE,
        "今天天气很好，我们去公园散步。",
        "Order 12345 ships on 2026-12-04 ٣٤٥",
        " \t\n ",
        ("lorem ipsum dolor 99 " * 150) + "qxzjkwpv " * 50,
    ],
    ids=["latin", "accents", "cyrillic", "cjk", "digits", "ws", "long"],
)
def test_scores_follow_the_contract(text):
    strategy = NGramClassifierStrategy(model=str(FIXTURE))
    assert strategy.predict_proba(text) == pytest.approx(
        reference_score(text), abs=1e-12
    )


def test_fixture_table_end_to_end(capsys):
    texts = [MASH, SENTENCE, CYRILLIC_MASH, CYRILLIC_SENTENCE]
    expected = [True, False, True, False]
    strategy = NGramClassifierStrategy(model=str(FIXTURE))
    assert [strategy.predict(text) for text in texts] == expected

    ensemble = EnsembleDetector(
        strategies=[Strategy.NGRAM_CLASSIFIER], model=str(FIXTURE)
    )
    assert ensemble.predict(texts) == expected

    argv = ["check", "--strategy", "ngram_classifier", "--model"]
    args = [arg for text in texts for arg in ("-t", text)]
    code = main(argv + [str(FIXTURE)] + args)
    assert code == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{'garbled' if flag else 'clean'}\t{text}"
        for text, flag in zip(texts, expected)
    ]


def test_pickle_round_trip():
    detector = GarbleDetector(Strategy.NGRAM_CLASSIFIER, model=str(FIXTURE))
    texts = [MASH, SENTENCE, CYRILLIC_MASH]
    clone = pickle.loads(pickle.dumps(detector))
    assert clone.predict_proba(texts) == detector.predict_proba(texts)


def test_default_table_is_not_bundled_yet():
    with pytest.raises(FileNotFoundError, match="not bundled"):
        GarbleDetector(Strategy.NGRAM_CLASSIFIER)
