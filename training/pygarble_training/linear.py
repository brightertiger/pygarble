"""The linear character n-gram classifier of LINEAR-CONTRACT.md.

  python -m pygarble_training.linear CONFIG [--set key=value ...]

Features: the contract's hashed binary character n-grams, computed by
`buckets` (the pure-Python reference of the scoring definition) over a few
million rows materialised with a fixed seed exactly like the transformer's
batch stream (dataset.make_rows: clean store rows, half of them augmented;
positives from the generators and the real-positive store at the shares
real_mix computes under the same caps; train.standalone.share of the clean
rows replaced by standalone frequent-token rows, standalone.py), in
`linear.workers` processes. Rows are scaled by 1 / sqrt(|S|) as in the
contract.

Fits (scikit-learn, one `fit` each; `linear.methods`, default both): plain
logistic regression and NB-SVM
(features scaled by the log-count ratio r, ratio folded into the weights
afterwards) at every `linear.bits`. The method with the better validation
F1 is kept; of its bit widths the smallest within `linear.f1_tolerance` of
the best is shipped. One Platt fit on the validation logits is folded into
scale and bias, the weights are quantised to int8 (one scale, clipped at a
percentile of `linear.clip_percentiles`) and the run stops unless at least
`linear.min_agree` of validation decisions match the float model.

Writes RUN/ngram_classifier.bin, RUN/ngram_classifier.json and
RUN/shares.json; with standalone rows also RUN/valid_standalone.jsonl
(`linear.standalone_valid_rows` clean rows from the held-out tokens, own
seed), scored alongside. evaluate.py then scores through `Scorer`.
"""

import argparse
import array
import collections
import hashlib
import json
import math
import os
import random
import time
import unicodedata
import zlib

import numpy as np

from . import cache_key, data_dir, load_config, resolve, run_dir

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
_DIGITS = None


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


def _digit_table():
    """str.translate table equal to `"0" if c.isdigit() else c`."""
    global _DIGITS
    if _DIGITS is None:
        _DIGITS = {
            c: "0"
            for c in range(0x110000)
            if c != 0x30 and not 0xD800 <= c < 0xE000 and chr(c).isdigit()
        }
    return _DIGITS


def sorted_unique(keys):
    """np.unique of an int64 array: sort, keep the first of each run."""
    k = np.sort(keys)
    if len(k) < 2:
        return k
    keep = np.empty(len(k), bool)
    keep[0] = True
    np.not_equal(k[1:], k[:-1], out=keep[1:])
    return k[keep]


def _utf8(cp):
    """UTF-8 bytes (n, 4) and lengths of an array of code points."""
    n = np.where(cp < 0x80, 1, np.where(cp < 0x800, 2, 3))
    n = np.where(cp >= 0x10000, 4, n).astype(np.int8)
    b = np.zeros((len(cp), 4), np.uint32)
    cont = 0x80 | (cp & 0x3F)
    b[:, 0] = np.select(
        [n == 1, n == 2, n == 3],
        [cp, 0xC0 | (cp >> 6), 0xE0 | (cp >> 12)],
        0xF0 | (cp >> 18),
    )
    b[:, 1] = np.select(
        [n == 2, n == 3],
        [cont, 0x80 | ((cp >> 6) & 0x3F)],
        0x80 | ((cp >> 12) & 0x3F),
    )
    b[:, 2] = np.where(n == 3, cont, 0x80 | ((cp >> 6) & 0x3F))
    b[:, 3] = cont
    return b, n


def encode_fast(texts, bits, ngram_min=1, ngram_max=5, max_chars=2000):
    """`buckets` of every text, vectorised over the batch: -> (row
    lengths int32, sorted bucket indices int32 back to back). Same
    normalisation and the same crc32 of the UTF-8 n-grams (a running
    crc per start position, one character at a time); a text that cannot
    be encoded (a lone surrogate) gets no buckets."""
    digits, table = _digit_table(), crc_table()
    parts, lens = [], np.zeros(len(texts), np.int64)
    for k, text in enumerate(texts):
        t = unicodedata.normalize("NFKC", text[:max_chars]).lower()
        t = " ".join(t.translate(digits).split())
        if not t:
            continue
        try:
            t.encode("utf-8")
        except UnicodeEncodeError:
            continue
        parts.append(" " + t + " ")
        lens[k] = len(parts[-1])
    if not parts:
        return np.zeros(len(texts), np.int32), np.zeros(0, np.int32)
    cp = np.frombuffer("".join(parts).encode("utf-32-le"), np.uint32)
    byte, nbytes = _utf8(cp)
    rows = np.repeat(np.arange(len(texts)), lens)
    end = np.repeat(np.cumsum(lens), lens)  # end of each position's row
    pos = np.arange(len(cp))
    s = np.full(len(cp), 0xFFFFFFFF, np.uint32)
    mask, keys = np.uint32((1 << bits) - 1), []
    N = len(cp)
    for n in range(1, ngram_max + 1):
        sh = n - 1  # the character added at this step: position + sh
        ok = (pos + sh) < end
        nb = np.zeros(N, np.int8)
        nb[: N - sh] = nbytes[sh:]
        for k in range(4):
            act = ok & (nb > k)
            if not act.any():
                break
            bk = np.zeros(N, np.uint32)
            bk[: N - sh] = byte[sh:, k]
            s = np.where(act, crc_step(s, bk, table), s)
        if n >= ngram_min:
            h = (s ^ np.uint32(0xFFFFFFFF)) & mask
            keys.append((rows[ok].astype(np.int64) << bits) | h[ok])
    key = sorted_unique(np.concatenate(keys))
    counts = np.bincount(key >> bits, minlength=len(texts))
    return counts.astype(np.int32), (key & int(mask)).astype(np.int32)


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


# --- features ----------------------------------------------------------


def _encode(texts, bits, lo, hi, max_chars):
    """-> (row lengths int32, bucket indices int32, back to back)."""
    lens, idx = array.array("i"), array.array("i")
    for t in texts:
        s = buckets(t, bits, lo, hi, max_chars)
        lens.append(len(s))
        idx.extend(s)
    return np.frombuffer(lens, np.int32), np.frombuffer(idx, np.int32)


_WORKER = {}


def _pool_task(job):
    """The rows of one generator pool, encoded: like dataset.pool_batches,
    one seeded generator per pool and its own generator context."""
    from . import dataset

    k, half, seed, store_path, mix, p_augment, enc, sa, excl = job
    if _WORKER.get("path") != store_path:
        from .standalone import Standalone

        _WORKER.update(
            path=store_path,
            store=dataset.Store(store_path),
            mix=dataset.RealMix(mix) if mix else None,
            sa=Standalone(sa["path"], sa["p"]) if sa else None,
            exclusion=dataset.Exclusion.load(excl),
        )
    rng = random.Random(f"{seed}:linear:pool:{k}")
    rows = dataset.make_rows(
        rng,
        _WORKER["store"],
        half,
        half,
        p_augment,
        real=_WORKER["mix"],
        standalone=_WORKER["sa"],
        exclusion=_WORKER["exclusion"],
    )
    lens, idx = _encode([r[0] for r in rows], *enc)
    labels = np.array([r[1] for r in rows], np.int8)
    tags = collections.Counter(
        r[2] for r in rows if r[1] == 1 or r[2].startswith("standalone")
    )
    return lens, idx, labels, tags


def _valid_task(job):
    texts, enc = job
    return _encode(texts, *enc)


def _stack(parts):
    lens = np.concatenate([p[0] for p in parts])
    indptr = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(lens, out=indptr[1:])
    return indptr, np.concatenate([p[1] for p in parts])


def _cached(path, build):
    """Arrays (indptr, indices, labels) saved under `path`, built once."""
    names = ("indptr", "indices", "labels")
    files = [os.path.join(path, f"{n}.npy") for n in names]
    extra = os.path.join(path, "extra.json")
    if all(os.path.exists(f) for f in files + [extra]):
        print(f"features: cached in {path}", flush=True)
        with open(extra) as f:
            return [np.load(f) for f in files] + [json.load(f)]
    arrays, info = build()
    os.makedirs(path, exist_ok=True)
    for f, a in zip(files, arrays):
        np.save(f, a)
    with open(extra, "w") as f:
        json.dump(info, f)
    return list(arrays) + [info]


def train_features(cfg, mix, enc, sa=None):
    import multiprocessing as mp

    L = cfg["linear"]
    half = L.get("pool_rows", 2048)
    pools = max(1, L["rows"] // (2 * half))
    jobs = [
        (
            k,
            half,
            cfg["seed"],
            data_dir(cfg, "store"),
            mix,
            cfg["train"]["p_augment"],
            enc,
            sa,
            data_dir(cfg, "exclude_keys.json"),
        )
        for k in range(pools)
    ]

    def build():
        t0, parts, tags = time.time(), [], collections.Counter()
        with mp.get_context("fork").Pool(L.get("workers", 8)) as pool:
            for i, p in enumerate(pool.imap(_pool_task, jobs)):
                parts.append(p)
                tags.update(p[3])
                if (i + 1) % 50 == 0 or i + 1 == pools:
                    print(
                        f"features: pool {i + 1}/{pools}, "
                        f"{time.time() - t0:.0f} s",
                        flush=True,
                    )
        indptr, idx = _stack(parts)
        labels = np.concatenate([p[2] for p in parts])
        return (indptr, idx, labels), {"positive_tags": dict(tags)}

    return _cached(train_cache(cfg, mix, enc, sa), build)


def valid_features(cfg, rows, enc):
    import multiprocessing as mp

    texts = [r["text"] for r in rows]
    n = cfg["linear"].get("workers", 8)
    step = -(-len(texts) // n)
    jobs = [(texts[a : a + step], enc) for a in range(0, len(texts), step)]

    def build():
        with mp.get_context("fork").Pool(n) as pool:
            parts = pool.map(_valid_task, jobs)
        indptr, idx = _stack(parts)
        return (indptr, idx, np.array([r["label"] for r in rows], np.int8)), {}

    return _cached(valid_cache(cfg, enc), build)


def _cache_path(cfg, name, **parts):
    d = resolve(cfg["linear"].get("cache_dir", "runs/linear_cache"))
    return os.path.join(d, f"{name}_{cache_key(**parts)}")


def train_cache(cfg, mix, enc, sa=None):
    """The directory of the training features: one per set of values that
    changes the rows or their encoding (enc: widest bits, n-gram range,
    max_chars)."""
    L = cfg["linear"]
    return _cache_path(
        cfg,
        "train",
        seed=cfg["seed"],
        rows=L["rows"],
        pool_rows=L.get("pool_rows", 2048),
        data=data_dir(cfg),
        p_augment=cfg["train"]["p_augment"],
        real=mix,
        standalone=sa,
        enc=enc,
    )


def valid_cache(cfg, enc):
    return _cache_path(cfg, "valid", data=data_dir(cfg), enc=enc)


def design(indptr, idx, bits, base_bits):
    """CSR of the contract's features at `bits`: 1 / sqrt(|S|) on each
    bucket of S. Lower widths mask the base buckets (crc & (2**bits - 1)
    keeps the low bits) and merge the buckets that now coincide."""
    from scipy import sparse

    n = len(indptr) - 1
    if bits < base_bits:
        idx = idx & np.int32((1 << bits) - 1)
    data = np.ones(len(idx), np.float32)
    X = sparse.csr_matrix((data, idx, indptr), shape=(n, 1 << bits))
    if bits < base_bits:
        X.sum_duplicates()
    nnz = np.diff(X.indptr)
    norm = (1.0 / np.sqrt(np.maximum(nnz, 1))).astype(np.float32)
    X.data = np.repeat(norm, nnz)
    return X


def nb_ratio(X, y, alpha):
    """log((p / |p|) / (q / |q|)) of the binary bucket counts per class."""
    nnz = np.diff(X.indptr)
    pos = np.repeat(y.astype(bool), nnz)
    d = X.shape[1]
    p = alpha + np.bincount(X.indices[pos], minlength=d)
    q = alpha + np.bincount(X.indices[~pos], minlength=d)
    return np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)


def scale_columns(X, r, chunk=50_000_000):
    for a in range(0, X.nnz, chunk):
        X.data[a : a + chunk] *= r[X.indices[a : a + chunk]]


def f1(y, z):
    from .evaluate import f1_report

    return f1_report(y, (z >= 0).astype(int))


def fit(X, y, L):
    from sklearn.linear_model import LogisticRegression

    t0 = time.time()
    m = LogisticRegression(
        C=float(L.get("C", 1.0)),
        max_iter=int(L.get("max_iter", 500)),
        tol=float(L.get("tol", 1e-4)),
    )
    m.fit(X, y)
    info = {
        "seconds": round(time.time() - t0),
        "n_iter": int(np.max(m.n_iter_)),
    }
    return m.coef_[0].astype(np.float64), float(m.intercept_[0]), info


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


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.linear")
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    from .dataset import real_mix
    from .evaluate import read_valid
    from .standalone import ensure_tables, valid_rows

    L = cfg["linear"]
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    bits_list = sorted(L["bits"])
    base = bits_list[-1]
    lo, hi, mc = L["ngram_min"], L["ngram_max"], L["max_chars"]
    enc = (base, lo, hi, mc)
    n_pos = L["rows"] // 2
    shares, mix = real_mix(
        data_dir(cfg, "positives"), cfg["train"].get("real") or {}, n_pos, 2
    )
    print("positives:", json.dumps(shares), flush=True)

    sa = ensure_tables(cfg, L.get("workers", 8))
    print("standalone frequent-token rows:", sa, flush=True)
    t0 = time.time()
    indptr, idx, y, extra = train_features(cfg, mix, enc, sa)
    shares["drawn"] = extra["positive_tags"]
    with open(os.path.join(out, "shares.json"), "w") as f:
        json.dump(shares, f, indent=1)
    rows = read_valid(cfg)
    v_indptr, v_idx, vy, _ = valid_features(cfg, rows, enc)
    print(
        f"features: {len(y)} train rows ({int(y.sum())} positives), "
        f"{len(idx)} buckets set; {len(vy)} valid rows; "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )

    methods = L.get("methods", ["logreg", "nbsvm"])
    grid, models = [], {}
    for bits in sorted(bits_list, reverse=True):
        X = design(indptr, idx, bits, base)
        Xv = design(v_indptr, v_idx, bits, base)
        r = nb_ratio(X, y, float(L.get("nb_alpha", 1.0)))
        for method in methods:
            if method == "nbsvm":
                scale_columns(X, r)
            print(f"fit {method} bits {bits}, nnz {X.nnz}", flush=True)
            w, b, info = fit(X, y, L)
            if method == "nbsvm":
                w = w * r
            m = f1(vy, Xv @ w + b)
            rec = {"method": method, "bits": bits, **info, **m}
            print("fitted", json.dumps(rec), flush=True)
            grid.append(rec)
            models[(method, bits)] = (w, b)
        del X, Xv

    best_f1 = {
        meth: max(g["f1"] for g in grid if g["method"] == meth)
        for meth in methods
    }
    method = max(best_f1, key=lambda k: (best_f1[k], k == "nbsvm"))
    tol = float(L.get("f1_tolerance", 0.003))
    bits = min(
        g["bits"]
        for g in grid
        if g["method"] == method and g["f1"] >= best_f1[method] - tol
    )
    w, b = models[(method, bits)]
    print(f"shipping {method} at bits {bits}", flush=True)

    Xv = design(v_indptr, v_idx, bits, base)
    z = Xv @ w + b
    pa, pb = platt(z, vy)
    w_cal, b_cal = w * pa, b * pa + pb
    q, s, agree, qrec = quantise(
        w_cal, b_cal, Xv, L.get("clip_percentiles", [100, 99.99, 99.9])
    )
    z_float = Xv @ w_cal + b_cal
    z_int8 = Xv @ q.astype(np.float64) * s + b_cal
    metrics = {
        "validation_float": f1(vy, z_float),
        "validation_int8": f1(vy, z_int8),
        "int8_agree": agree,
        "grid": grid,
        "best_f1": best_f1,
    }
    print("int8:", json.dumps({**qrec, "agree": agree}), flush=True)
    if sa:
        n_sa = int(L.get("standalone_valid_rows", 1000))
        sa_rows = valid_rows(sa["path"], n_sa, cfg["seed"])
        with open(os.path.join(out, "valid_standalone.jsonl"), "w") as f:
            for r in sa_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s_indptr, s_idx = _stack([_encode([r["text"] for r in sa_rows], *enc)])
        Xs = design(s_indptr, s_idx, bits, base)
        zs_f = Xs @ w_cal + b_cal
        zs_q = Xs @ q.astype(np.float64) * s + b_cal
        metrics["standalone_valid"] = {
            "rows": n_sa,
            "fpr_float": float(np.mean(zs_f >= 0)),
            "fpr_int8": float(np.mean(zs_q >= 0)),
            "int8_agree": float(np.mean((zs_f >= 0) == (zs_q >= 0))),
        }
        print("standalone valid:", json.dumps(metrics["standalone_valid"]))
    data = q.tobytes()
    meta = {
        "format": FORMAT,
        "bits": bits,
        "ngram_min": lo,
        "ngram_max": hi,
        "max_chars": mc,
        "scale": s,
        "bias": b_cal,
        "sha256": hashlib.sha256(data).hexdigest(),
        "training": {
            "method": method,
            "C": float(L.get("C", 1.0)),
            "rows": int(len(y)),
            "positives": int(y.sum()),
            "seed": cfg["seed"],
            "platt": {"a": pa, "b": pb},
            "quantisation": qrec,
            "nonzero_weights": int(np.count_nonzero(q)),
            "positives_seen": shares,
        },
        "metrics": metrics,
    }
    with open(os.path.join(out, BIN), "wb") as f:
        f.write(data)
    write_meta(out, meta)
    # the pure-Python reference on the written files against numpy
    scorer = Scorer(out)
    k = min(len(rows), int(L.get("check_rows", 2000)))
    ref = np.array([scorer.score(r["text"]) for r in rows[:k]])
    p_np = 1 / (1 + np.exp(-z_int8[:k]))
    empty = np.diff(v_indptr[: k + 1]) == 0
    p_np[empty] = 0.0
    metrics["reference_check"] = {
        "rows": k,
        "max_abs_diff": float(np.max(np.abs(ref - p_np))),
        "decisions_equal": float(np.mean((ref >= 0.5) == (p_np >= 0.5))),
    }
    write_meta(out, meta)
    print("reference check:", json.dumps(metrics["reference_check"]))
    print(
        "validation float",
        json.dumps(metrics["validation_float"]),
        "int8",
        json.dumps(metrics["validation_int8"]),
        flush=True,
    )
    if agree < float(L.get("min_agree", 0.995)):
        raise SystemExit(f"int8 gate: agreement {agree:.4%} below the gate")
    if metrics["reference_check"]["max_abs_diff"] > 1e-6:
        raise SystemExit("the pure-Python scorer disagrees with numpy")


if __name__ == "__main__":
    main()
