"""linear.py against the contract's scoring definition (torch-free)."""

import hashlib
import json
import math
import unicodedata
import zlib

import pytest
from pygarble_training.linear import BIN, META, Scorer, buckets

TEXTS = [
    "Hello, World! naïve café",
    "Привет, как дела?",
    "这是一个测试句子，用于检查。",
    "Order 12345 shipped on 2024-06-01 ٣٤٥",
    "   \t\n  ",
    "asdf qwer " * 400,  # longer than max_chars
]


def contract_buckets(text, bits, lo=1, hi=5, max_chars=2000):
    t = text[:max_chars]
    t = unicodedata.normalize("NFKC", t).lower()
    t = "".join("0" if c.isdigit() else c for c in t)
    t = " ".join(t.split())
    if not t:
        return None
    t = " " + t + " "
    return {
        zlib.crc32(t[i : i + n].encode("utf-8")) & (2**bits - 1)
        for n in range(lo, hi + 1)
        for i in range(len(t) - n + 1)
    }


@pytest.mark.parametrize("text", TEXTS)
def test_buckets_match_contract(text):
    want = contract_buckets(text, 12)
    got = buckets(text, 12)
    assert got == sorted(want or ())
    assert len(text) <= 2000 or buckets(text[:2000], 12) == got


def test_scorer_matches_contract(tmp_path):
    bits = 10
    w = bytes((i * 37) % 256 for i in range(2**bits))
    meta = {
        "format": 1,
        "bits": bits,
        "ngram_min": 1,
        "ngram_max": 5,
        "max_chars": 2000,
        "scale": 0.03,
        "bias": -0.2,
        "sha256": hashlib.sha256(w).hexdigest(),
    }
    (tmp_path / BIN).write_bytes(w)
    (tmp_path / META).write_text(json.dumps(meta))
    scorer = Scorer(str(tmp_path))
    signed = [b - 256 if b > 127 else b for b in w]
    for text in TEXTS:
        s = contract_buckets(text, bits)
        if not s:
            assert scorer.score(text) == 0.0
            continue
        z = meta["bias"] + meta["scale"] * sum(signed[h] for h in s) / (
            math.sqrt(len(s))
        )
        assert scorer.score(text) == pytest.approx(1 / (1 + math.exp(-z)))
