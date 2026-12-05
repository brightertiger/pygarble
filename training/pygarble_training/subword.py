"""The subword linear classifier of PIECE-CONTRACT.md: features and scorer.

Features of one text (the contract's scoring definition): the pieces of a
pretrained multilingual tokenizer (`tokenizers`, no special tokens, text
cut at max_chars), the crc32 buckets of adjacent piece pairs, and two
shape bins (pieces per character, share of single-character pieces).

`features` is the reference implementation (plain Python, one text);
`Featuriser.encode` computes the same feature sets for a batch with numpy
(the pair crc32 vectorised), checked against `features` in every run.
`Scorer` scores a directory written by bigfit.py the way the package does.
`prune_vocab` writes a tokenizer.json kept to the pieces seen in the corpus
plus every single-character piece, ids remapped in order.

A piece is one character long when, after dropping a leading word-boundary
marker (U+2581 when more follows), it is one character; byte-fallback
pieces (<0xNN>) count as one character.
"""

import bisect
import hashlib
import json
import math
import os
import struct
import zlib

import numpy as np

from .linear import crc_step, crc_table, sorted_unique

FORMAT = 1
BIN = "subword_classifier.bin"
META = "subword_classifier.json"
TOKENIZER = "tokenizer.json"
MARKER = "▁"


def load_tokenizer(path):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from tokenizers import Tokenizer

    with open(path, encoding="utf-8") as f:
        tok = Tokenizer.from_str(f.read())
    tok.no_truncation()
    tok.no_padding()
    return tok


def is_single(piece):
    if piece is None:
        return False
    if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
        return True
    if piece.startswith(MARKER) and len(piece) > 1:
        piece = piece[1:]
    return len(piece) == 1


def single_flags(tok):
    """uint8 per id: 1 when the piece is one character long."""
    n = tok.get_vocab_size(with_added_tokens=True)
    return np.array(
        [is_single(tok.id_to_token(i)) for i in range(n)], np.uint8
    )


def shape_size(edges1, edges2):
    return len(edges1) + 1 + len(edges2) + 1


def features(tok, single, text, pair_bits, shape, edges1, edges2, mc=2000):
    """The contract's feature set F of one text (a sorted list)."""
    t = text[:mc]
    ids = tok.encode(t, add_special_tokens=False).ids
    if not ids:
        return []
    p0 = len(single)
    f = set(ids)
    if pair_bits:
        m = (1 << pair_bits) - 1
        f |= {
            p0 + (zlib.crc32(struct.pack("<II", a, b)) & m)
            for a, b in zip(ids, ids[1:])
        }
    if shape:
        s0 = p0 + (1 << pair_bits)
        q1 = len(ids) / max(1, len(t.strip()))
        q2 = sum(single[i] for i in ids) / len(ids)
        f.add(s0 + bisect.bisect_right(edges1, q1))
        f.add(s0 + len(edges1) + 1 + bisect.bisect_right(edges2, q2))
    return sorted(f)


def pair_crc(a, b, table):
    """zlib.crc32(struct.pack("<II", a, b)) for arrays a, b."""
    s = np.full(len(a), 0xFFFFFFFF, np.uint32)
    for v in (a, b):
        v = v.astype(np.uint32)
        for k in range(4):
            s = crc_step(s, (v >> np.uint32(8 * k)) & np.uint32(0xFF), table)
    return s ^ np.uint32(0xFFFFFFFF)


class Featuriser:
    """Base encoding for training: pieces, pair buckets at `pair_bits`
    and both shape bins (the largest design; smaller ones are derived by
    `derive`)."""

    def __init__(self, tokenizer_path, pair_bits, edges1, edges2, mc=2000):
        self.tok = load_tokenizer(tokenizer_path)
        self.single = single_flags(self.tok)
        self.p0 = len(self.single)
        self.pair_bits = pair_bits
        self.edges1 = np.asarray(edges1, np.float64)
        self.edges2 = np.asarray(edges2, np.float64)
        self.mc = mc
        self.dim = self.p0 + (1 << pair_bits) + shape_size(edges1, edges2)

    def ids(self, texts):
        cut = [t[: self.mc] for t in texts]
        encs = self.tok.encode_batch(cut, add_special_tokens=False)
        return cut, [e.ids for e in encs]

    def shape_q(self, texts):
        """(q1, q2) per text (nan for a text without pieces)."""
        cut, ids = self.ids(texts)
        lens = np.array([len(i) for i in ids], np.int64)
        flat = np.fromiter(
            (x for i in ids for x in i), np.int64, count=int(lens.sum())
        )
        rows = np.repeat(np.arange(len(ids)), lens)
        n_chars = np.array([max(1, len(t.strip())) for t in cut], np.int64)
        n_single = np.bincount(
            rows, weights=self.single[flat], minlength=len(ids)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            q1 = np.where(lens > 0, lens / n_chars, np.nan)
            q2 = np.where(lens > 0, n_single / lens, np.nan)
        return q1, q2

    def encode(self, texts):
        """-> (row lengths int32, sorted feature indices int32)."""
        cut, ids = self.ids(texts)
        n = len(ids)
        lens = np.array([len(i) for i in ids], np.int64)
        flat = np.fromiter(
            (x for i in ids for x in i), np.int64, count=int(lens.sum())
        )
        rows = np.repeat(np.arange(n), lens)
        keys = [rows * self.dim + flat]
        same = rows[:-1] == rows[1:]
        h = pair_crc(flat[:-1][same], flat[1:][same], crc_table())
        h = h & np.uint32((1 << self.pair_bits) - 1)
        keys.append(rows[:-1][same] * self.dim + self.p0 + h.astype(np.int64))
        has = lens > 0
        n_chars = np.array([max(1, len(t.strip())) for t in cut], np.int64)
        n_single = np.bincount(rows, weights=self.single[flat], minlength=n)
        q1 = lens[has] / n_chars[has]
        q2 = n_single[has] / lens[has]
        s0 = self.p0 + (1 << self.pair_bits)
        r = np.flatnonzero(has)
        b1 = np.searchsorted(self.edges1, q1, side="right")
        b2 = np.searchsorted(self.edges2, q2, side="right")
        keys.append(r * self.dim + s0 + b1)
        keys.append(r * self.dim + s0 + len(self.edges1) + 1 + b2)
        key = sorted_unique(np.concatenate(keys))
        counts = np.bincount(key // self.dim, minlength=n).astype(np.int32)
        return counts, (key % self.dim).astype(np.int32)

    def reference(self, text, pair_bits=None, shape=True):
        return features(
            self.tok,
            self.single,
            text,
            self.pair_bits if pair_bits is None else pair_bits,
            shape,
            list(self.edges1),
            list(self.edges2),
            self.mc,
        )


def derive_index(idx, p0, base_bits, pair_bits, shape):
    """Base feature indices -> the indices of a smaller design (pair
    buckets masked to `pair_bits`, 0 = no pairs; shape bins kept or not);
    -1 marks a dropped feature. Design size: p0 + 2**pair_bits (+ the
    shape bins)."""
    idx = idx.astype(np.int64)
    out = idx.copy()
    pair = (idx >= p0) & (idx < p0 + (1 << base_bits))
    shp = idx >= p0 + (1 << base_bits)
    if pair_bits:
        out[pair] = p0 + ((idx[pair] - p0) & ((1 << pair_bits) - 1))
    else:
        out[pair] = -1
    if shape:
        out[shp] = idx[shp] - (1 << base_bits) + (1 << pair_bits)
    else:
        out[shp] = -1
    return out


class Scorer:
    """The contract's scorer on a directory holding tokenizer.json,
    subword_classifier.bin and subword_classifier.json."""

    def __init__(self, model_dir):
        with open(os.path.join(model_dir, META), "rb") as f:
            self.meta = m = json.loads(f.read().decode("utf-8"))
        if m.get("format") != FORMAT:
            raise ValueError(f"unsupported format {m.get('format')}")
        files = {}
        for name in (BIN, TOKENIZER):
            with open(os.path.join(model_dir, name), "rb") as f:
                files[name] = f.read()
            if hashlib.sha256(files[name]).hexdigest() != m["sha256"][name]:
                raise ValueError(f"{name}: sha256 mismatch")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_str(files[TOKENIZER].decode("utf-8"))
        self.tok.no_truncation()
        self.tok.no_padding()
        v, pb = m["vocab_size"], m["pair_bits"]
        self.e1, self.e2 = m["edges_pieces_per_char"], m["edges_single_share"]
        n_w = (
            v + (1 << pb) + (shape_size(self.e1, self.e2) if m["shape"] else 0)
        )
        data = files[BIN]
        if len(data) != n_w + v:
            raise ValueError(f"{BIN}: {len(data)} bytes, expected {n_w + v}")
        self.w = list(struct.unpack(f"{n_w}b", data[:n_w]))
        self.single = list(data[n_w:])
        self.pb, self.shape, self.mc = pb, m["shape"], m["max_chars"]
        self.scale, self.bias = float(m["scale"]), float(m["bias"])

    def score(self, text):
        f = features(
            self.tok,
            self.single,
            text,
            self.pb,
            self.shape,
            self.e1,
            self.e2,
            self.mc,
        )
        if not f:
            return 0.0
        w = self.w
        z = self.bias + self.scale * sum(w[i] for i in f) / math.sqrt(len(f))
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)


def prune_vocab(tokenizer_json, seen=None, top=0, order=None):
    """tokenizer.json (dict, changed in place) kept to every
    single-character, byte-fallback, added or special piece plus the
    pieces with seen[id] and, while fewer than `top` are kept, the next
    pieces of `order` (ids, best first); ids keep their order. Unigram only
    (dropping pieces a text does not use leaves its best segmentation
    unchanged). -> kept old ids."""
    t, m = tokenizer_json, tokenizer_json["model"]
    kind = m.get("type") or (
        "Unigram" if isinstance(m.get("vocab"), list) else "?"
    )
    if kind != "Unigram":
        raise SystemExit(f"cannot prune a {kind} tokenizer")
    n = len(m["vocab"])
    keep = np.zeros(n, bool)
    if seen is not None:
        keep |= np.asarray(seen[:n], bool)
    for i, (piece, _score) in enumerate(m["vocab"]):
        if is_single(piece) or piece == MARKER:
            keep[i] = True
    for a in t["added_tokens"]:
        keep[a["id"]] = True
    if top and order is not None:
        k = int(keep.sum())
        for i in order:
            if k >= top:
                break
            if not keep[i]:
                keep[i] = True
                k += 1
    old = np.flatnonzero(keep)
    new = {int(o): k for k, o in enumerate(old)}
    m["vocab"] = [m["vocab"][o] for o in old]
    if m.get("unk_id") is not None:
        m["unk_id"] = new[m["unk_id"]]
    for a in t["added_tokens"]:
        a["id"] = new[a["id"]]
    pp = t.get("post_processor")
    if pp is not None:
        if pp["type"] == "TemplateProcessing":
            for s in pp["special_tokens"].values():
                s["ids"] = [new[i] for i in s["ids"]]
        elif pp["type"] == "RobertaProcessing":
            for k in ("sep", "cls"):
                pp[k] = [pp[k][0], new[pp[k][1]]]
    t["truncation"], t["padding"] = None, None
    return old
