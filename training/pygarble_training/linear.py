"""The linear character n-gram classifier of LINEAR-CONTRACT.md: the
model format and what its fit shares.

`buckets` is the pure-Python reference of the scoring definition and
`Scorer` scores with a written model (ngram_classifier.bin and .json);
linear_v3.py fits it. `platt` and `quantise` turn float weights into the
shipped int8 table; `crc_table`, `crc_step` and `sorted_unique` serve the
batch encoder of subword.py.
"""

import array
import hashlib
import json
import math
import os
import unicodedata
import zlib

import numpy as np

FORMAT = 1
BIN = "ngram_classifier.bin"
META = "ngram_classifier.json"


def buckets(text, bits, ngram_min=1, ngram_max=5, max_chars=2000):
    """The bucket set S of the contract, sorted (empty for empty text)."""
    t = unicodedata.normalize("NFKC", text[:max_chars]).lower()
    t = "".join("0" if c.isdigit() else c for c in t)
    t = " ".join(t.split())
    if not t:
        return []
    t = " " + t + " "
    mask, crc, n_t = (1 << bits) - 1, zlib.crc32, len(t)
    return sorted(
        {
            crc(t[i : i + n].encode("utf-8")) & mask
            for n in range(ngram_min, ngram_max + 1)
            for i in range(n_t - n + 1)
        }
    )


CRC_TABLE = None


def crc_table():
    """The table of zlib's crc32 (reflected polynomial 0xEDB88320)."""
    global CRC_TABLE
    if CRC_TABLE is None:
        t = np.zeros(256, np.uint32)
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
            t[i] = c
        CRC_TABLE = t
    return CRC_TABLE


def crc_step(s, byte, table):
    """One byte into the running (pre-inverted) crc32 states `s`."""
    return table[(s ^ byte) & np.uint32(0xFF)] ^ (s >> np.uint32(8))


def sorted_unique(keys):
    """np.unique of an int64 array: sort, keep the first of each run."""
    k = np.sort(keys)
    if len(k) < 2:
        return k
    keep = np.empty(len(k), bool)
    keep[0] = True
    np.not_equal(k[1:], k[:-1], out=keep[1:])
    return k[keep]


class Scorer:
    """The contract's scorer on a directory holding ngram_classifier.bin
    and .json; standard library only."""

    def __init__(self, model_dir):
        with open(os.path.join(model_dir, META), "rb") as f:
            self.meta = m = json.loads(f.read().decode("utf-8"))
        if m.get("format") != FORMAT:
            raise ValueError(f"unsupported format {m.get('format')}")
        with open(os.path.join(model_dir, BIN), "rb") as f:
            data = f.read()
        if len(data) != 1 << m["bits"]:
            raise ValueError(f"{BIN}: {len(data)} bytes, bits {m['bits']}")
        if hashlib.sha256(data).hexdigest() != m["sha256"]:
            raise ValueError(f"{BIN}: sha256 mismatch")
        self.w = array.array("b", data).tolist()
        self.args = (m["bits"], m["ngram_min"], m["ngram_max"], m["max_chars"])
        self.scale, self.bias = float(m["scale"]), float(m["bias"])

    def score(self, text):
        s = buckets(text, *self.args)
        if not s:
            return 0.0
        w = self.w
        z = self.bias + self.scale * sum(w[h] for h in s) / math.sqrt(len(s))
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)


# --- calibration and int8 ------------------------------------------------


def f1(y, z):
    from .evaluate import f1_report

    return f1_report(y, (z >= 0).astype(int))


def platt(z, y):
    """a, b of P(gibberish) = sigmoid(a z + b) fitted on (z, y)."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e6, max_iter=1000)
    m.fit(z.reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def quantise(w, bias, Xv, percentiles):
    """int8 weights, one scale per candidate percentile of |w| (nonzero);
    the candidate whose decisions agree most with the float model.
    -> (q, scale, agree, record)."""
    z_float = Xv @ w + bias
    nz = np.abs(w[w != 0])
    best, rec = None, []
    for pct in percentiles:
        s = float(np.percentile(nz, pct)) / 127
        q = np.clip(np.rint(w / s), -127, 127).astype(np.int8)
        z = Xv @ q.astype(np.float64) * s + bias
        agree = float(np.mean((z >= 0) == (z_float >= 0)))
        rec.append({"percentile": pct, "scale": s, "agree": agree})
        if best is None or agree > best[2]:
            best = (q, s, agree, pct)
    return best[0], best[1], best[2], {"chosen": best[3], "candidates": rec}


def write_meta(out, meta):
    with open(os.path.join(out, META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
