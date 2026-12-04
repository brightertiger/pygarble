"""subword.py against PIECE-CONTRACT.md's scoring definition (torch-free),
on a tiny Unigram tokenizer built in the test."""

import bisect
import hashlib
import json
import math
import struct
import zlib

import numpy as np
import pytest

tokenizers = pytest.importorskip("tokenizers")

from pygarble_training import subword  # noqa: E402

TEXTS = [
    "hello the world",
    "привет мир",
    "一二三 abc",
    "xqzv kkkk",
    "   ",
    "the " * 700,  # longer than max_chars
]
E1, E2 = [0.2, 0.35, 0.6], [0.25, 0.5]


@pytest.fixture
def tok_path(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = [("<unk>", 0.0), ("▁", -2.0)]
    vocab += [(c, -4.0) for c in "abcdefghijklmnopqrstuvwxyzпривемт一二三"]
    vocab += [("▁the", -1.0), ("▁hel", -1.5), ("lo", -1.5)]
    vocab += [("▁при", -1.5), ("wor", -2.5), ("ld", -2.5)]
    tok = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return str(path)


def contract(tok, text, pair_bits, shape, mc=2000):
    """F of the contract, written out independently."""
    ids = tok.encode(text[:mc], add_special_tokens=False).ids
    if not ids:
        return set()
    p0 = tok.get_vocab_size(with_added_tokens=True)
    one = [
        len(p[1:] if p.startswith("▁") and len(p) > 1 else p) == 1
        for p in (tok.id_to_token(i) for i in range(p0))
    ]
    f = set(ids)
    if pair_bits:
        f |= {
            p0 + (zlib.crc32(struct.pack("<II", a, b)) & (2**pair_bits - 1))
            for a, b in zip(ids, ids[1:])
        }
    if shape:
        s0 = p0 + 2**pair_bits
        q1 = len(ids) / max(1, len(text[:mc].strip()))
        q2 = sum(one[i] for i in ids) / len(ids)
        f |= {
            s0 + bisect.bisect_right(E1, q1),
            s0 + len(E1) + 1 + bisect.bisect_right(E2, q2),
        }
    return f


def test_features_match_contract(tok_path):
    fz = subword.Featuriser(tok_path, 12, E1, E2)
    lens, idx = fz.encode(TEXTS)
    a = 0
    for text, n in zip(TEXTS, lens):
        want = contract(fz.tok, text, 12, True)
        assert set(idx[a : a + n]) == want and len(want) == n
        assert fz.reference(text) == sorted(want)
        a += n
    # a smaller design derived from the base encoding (pairs at 8 bits)
    d = subword.derive_index(idx, fz.p0, 12, 8, True)
    a = 0
    for text, n in zip(TEXTS, lens):
        assert set(d[a : a + n]) == contract(fz.tok, text, 8, True)
        a += n


def test_scorer_matches_contract(tok_path, tmp_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    p0, pb = tok.get_vocab_size(with_added_tokens=True), 10
    n_w = p0 + 2**pb + len(E1) + 1 + len(E2) + 1
    rng = np.random.default_rng(0)
    w = rng.integers(-127, 128, n_w).astype(np.int8)
    one = subword.single_flags(tok)
    data = w.tobytes() + one.tobytes()
    raw = open(tok_path, "rb").read()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / subword.TOKENIZER).write_bytes(raw)
    (tmp_path / "m" / subword.BIN).write_bytes(data)
    meta = {
        "format": 1,
        "vocab_size": p0,
        "pair_bits": pb,
        "shape": True,
        "edges_pieces_per_char": E1,
        "edges_single_share": E2,
        "max_chars": 2000,
        "scale": 0.01,
        "bias": -0.2,
        "sha256": {
            subword.BIN: hashlib.sha256(data).hexdigest(),
            subword.TOKENIZER: hashlib.sha256(raw).hexdigest(),
        },
    }
    (tmp_path / "m" / subword.META).write_text(json.dumps(meta))
    sc = subword.Scorer(str(tmp_path / "m"))
    for text in TEXTS:
        f = contract(tok, text, pb, True)
        want = 0.0
        if f:
            z = -0.2 + 0.01 * sum(int(w[i]) for i in f) / math.sqrt(len(f))
            want = 1 / (1 + math.exp(-z))
        assert sc.score(text) == pytest.approx(want, abs=1e-12)
