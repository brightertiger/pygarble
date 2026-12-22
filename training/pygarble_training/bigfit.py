"""Out-of-core fits on the large clean corpus (BIGCORPUS-PLAN): the subword
classifier (PIECE-CONTRACT.md, subword.py; configs/subword.yaml). A
character n-gram table (LINEAR-CONTRACT.md, linear.py) fits the same way
with `bigfit.model: ngram` and `bits`.

  python -m pygarble_training.bigfit CONFIG [--set key=value ...]

Rows. Clean side: every complete shard of the corpus
(`bigfit.corpus`/clean/<lang>/<source>.txt.gz) except each language's
held-out source (manifest "heldout"), plus the transformer's clean store
(the already-wired rows and hard negatives). Every `test_every`-th corpus
line is kept out of training (the in-distribution test rows) and so is
every row equal to a validation, held-out-store, real-check or
short-token-slice text or to a sentence of one (corpus.validation_keys).
Of the clean rows, train.standalone.share become standalone frequent-token rows
(standalone.py, the v2 augmentation) and half of the others are augmented
(generators.augment). Positives: one per clean row, chunk by chunk, so the
volume matches the clean side per language: a real positive (the real
store, at the share dataset.real_mix gives under train.real's caps) or a
generated one from a generator context of the chunk's own rows plus rows of
every language from the store. Each chunk has its own seed, so a second
pass draws the same rows.

Pass 1 (`workers` processes, one streaming pass): exact per-feature class
counts (binary features: a feature counts once per row) for every design
the variants need, and a uniform sample of `sample_rows` rows kept as base
features. NB-SVM: features (1 / sqrt(|F|) per row) scaled by the
log-count ratio from the full counts, folded into the weights after the
fit. Fits (scikit-learn): LogisticRegression on the sample (`logreg`),
or SGDClassifier(log_loss) via partial_fit over shuffled chunks of a
second pass (`sgd`); `bigfit.compare_methods` names the variant both run
on, the better validation F1 is used for every variant.

Variants: subword (tokenizer, pair_bits, shape) per the contract's
comparisons, including XLM-R vocabularies pruned to bigfit.prune.sizes
pieces (single-character pieces, then the most frequent in the clean
rows; sizes and resident memory recorded); ngram a bits sweep. Every
tokenizer is encoded in the same pass, so all are fitted on the same
rows. Shipped: the smallest design within f1_tolerance of the best
validation F1 (or bigfit.ship; --reship VARIANT re-ships a saved fit),
with one Platt fit on the validation logits folded into scale and bias,
int8 (one scale, clip percentile with the best agreement), gate on
validation agreement; the reference scorer on the written files against
numpy.

Writes RUN/<model files>, RUN/bigfit.json (plan, counts, every fit,
choices), RUN/heldout_rows.jsonl (shared test rows: held-out source and
in-distribution rows per core language) unless bigfit.test_rows names a
file drawn with the same settings (ensure_test_rows).
"""

import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import shutil
import time
import zipfile

import numpy as np

from . import (
    CORE_LANGS,
    cache_key,
    data_dir,
    load_config,
    resolve,
    run_dir,
)
from .linear import sorted_unique

# --- corpus plan -----------------------------------------------------------


def read_manifest(corpus):
    p = os.path.join(corpus, "manifest.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def count_lines(path):
    n = 0
    with gzip.open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def shards(cfg):
    """-> (training shards, held-out shards, info). A shard: dict path,
    lang, source, rows."""
    B = cfg["bigfit"]
    corpus = B["corpus"]
    man = read_manifest(corpus)
    held = man.get("heldout", {})
    rows = {
        (s["lang"], s["id"]): s.get("rows")
        for s in man.get("sources", [])
        if "lang" in s and "id" in s
    }
    held_flag = {
        (s["lang"], s["id"])
        for s in man.get("sources", [])
        if s.get("heldout")
    }
    train, test = [], []
    clean = os.path.join(corpus, "clean")
    for lang in sorted(os.listdir(clean)) if os.path.isdir(clean) else []:
        for f in sorted(os.listdir(os.path.join(clean, lang))):
            if not f.endswith(".txt.gz"):
                continue  # *.part: still being written
            sid = f[: -len(".txt.gz")]
            sh = {
                "path": os.path.join(clean, lang, f),
                "lang": lang,
                "source": sid,
                "rows": rows.get((lang, sid)),
            }
            side = os.path.join(clean, lang, sid + ".json")
            if os.path.exists(side):  # per-shard stats of bigcorpus.py
                with open(side, encoding="utf-8") as fh:
                    st = json.load(fh)
                sh["rows"] = sh["rows"] or st.get("rows")
                if st.get("heldout"):
                    held_flag.add((lang, sid))
            if held.get(lang) == sid or (lang, sid) in held_flag:
                test.append(sh)
            else:
                train.append(sh)
    info = {
        "corpus": corpus,
        "done": os.path.exists(os.path.join(corpus, "DONE")),
        "heldout": {s["lang"]: s["source"] for s in test},
        "langs_without_heldout": sorted(
            {s["lang"] for s in train} - {s["lang"] for s in test}
        ),
    }
    return train, test, info


def fill_rows(shard_list, workers):
    need = [s for s in shard_list if not s["rows"]]
    if not need:
        return
    import multiprocessing as mp

    with mp.get_context("fork").Pool(workers) as pool:
        for s, n in zip(
            need, pool.map(count_lines, [s["path"] for s in need])
        ):
            s["rows"] = n


def plan_jobs(cfg, train, store_rows):
    """Segments of at most segment_rows lines; per-language cap
    max_rows_per_lang: every shard of the language keeps the same share of
    its lines, spread over the whole file (Leipzig files are sorted)."""
    B = cfg["bigfit"]
    seg = int(B.get("segment_rows", 1_000_000))
    cap = B.get("max_rows_per_lang")
    share = float(B.get("row_share", 1.0))  # of every shard and the store
    by_lang = collections.defaultdict(int)
    for s in train:
        by_lang[s["lang"]] += s["rows"]
    jobs = []
    for s in train:
        n, frac = s["rows"], share
        if cap and by_lang[s["lang"]] * share > cap:
            frac = cap / by_lang[s["lang"]]
        for a in range(0, n, seg):
            jobs.append(
                {
                    "kind": "shard",
                    "path": s["path"],
                    "lang": s["lang"],
                    "source": s["source"],
                    "a": a,
                    "b": min(n, a + seg),
                    "frac": frac,
                }
            )
    if B.get("store", True):
        for a in range(0, store_rows, seg):
            jobs.append(
                {
                    "kind": "store",
                    "lang": "*",
                    "source": "store",
                    "a": a,
                    "b": min(store_rows, a + seg),
                    "frac": share,
                }
            )
    for k, j in enumerate(jobs):
        j["id"] = k
    return jobs


def job_rows(j):
    return (j["b"] - j["a"]) * j.get("frac", 1.0)


def kept(i, frac):
    """Line i kept under a per-shard share `frac` (multiplicative hash)."""
    return frac >= 1.0 or ((i * 2654435761) & 0xFFFFFFFF) < frac * 2**32


# --- the rows ------------------------------------------------------------


class BenchmarkFilter:
    """The benchmark exclusion keys (DATA/exclude_keys.json, build_data.key
    of every benchmark text) applied to every row a model sees: generated
    and augmented rows, clean or positive, are redrawn when their key is a
    benchmark key (short keyboard mashes such as `sdfghjkl` coincide with
    benchmark rows by chance); `counts` records how many, per kind."""

    def __init__(self, cfg):
        from .build_data import key

        with open(data_dir(cfg, "exclude_keys.json"), encoding="utf-8") as f:
            self.keys = set(json.load(f))
        self.key = key
        self.counts = collections.Counter()

    def hit(self, text, kind):
        if self.key(text) in self.keys:
            self.counts[kind] += 1
            return True
        return False

    def draw(self, make, kind, tries=20):
        """make() until its text is not a benchmark text (None after
        `tries` hits: the row is dropped)."""
        for _ in range(tries):
            t = make()
            if not self.hit(t, kind):
                return t
        self.counts[kind + ":dropped"] += 1
        return None

    def rows(self, rows, name):
        """Rows ({"text", ...}) without benchmark texts."""
        keep = [r for r in rows if self.key(r["text"]) not in self.keys]
        self.counts[f"{name}:removed"] += len(rows) - len(keep)
        return keep


class Rows:
    """Draws the rows of a job, chunk by chunk (one worker process)."""

    def __init__(self, cfg, exclude, mix, sa, store_drop):
        from . import dataset
        from .standalone import Standalone

        self.cfg, self.B = cfg, cfg["bigfit"]
        self.store = dataset.Store(data_dir(cfg, "store"))
        self.mix = dataset.RealMix(mix) if mix else None
        self.sa = Standalone(sa["path"], sa["p"]) if sa else None
        self.bench = BenchmarkFilter(cfg)
        self.exclude = exclude | self.bench.keys  # raw rows as well
        self.store_drop = store_drop  # store source ids left out
        self.p_aug = cfg["train"]["p_augment"]
        self.test_every = int(self.B.get("test_every", 1000))
        self.chunk = int(self.B.get("chunk_rows", 50_000))
        rng = random.Random(f"{cfg['seed']}:bigfit:ctx")
        n = len(self.store)
        by_lang = self.store.lang_index()
        langs = sorted(by_lang)
        idx = []
        for k in range(int(self.B.get("ctx_store_rows", 1500))):
            pool = by_lang[langs[k % len(langs)]]
            idx.append(int(pool[rng.randrange(len(pool))]))
        self.ctx_rows = [
            (self.store.text(i), self.store.lang_of(i)) for i in idx
        ]
        self.store_n = n

    def _clean(self, job):
        """Chunks of clean (text, lang) rows of a job."""
        from .build_data import key

        buf, ex = [], self.exclude
        if job["kind"] == "shard":
            lang, te = job["lang"], self.test_every
            frac = job.get("frac", 1.0)
            with gzip.open(job["path"], "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i < job["a"]:
                        continue
                    if i >= job["b"]:
                        break
                    if i % te == te - 1 or not kept(i, frac):
                        continue
                    t = line.rstrip("\n")
                    if not t.strip() or key(t) in ex:
                        continue
                    buf.append((t, lang))
                    if len(buf) == self.chunk:
                        yield buf
                        buf = []
        else:
            st, drop = self.store, self.store_drop
            src = np.asarray(st.source[job["a"] : job["b"]])
            names = st.vocab["source"]
            frac = job.get("frac", 1.0)
            for k, i in enumerate(range(job["a"], job["b"])):
                if names[int(src[k])] in drop or not kept(i, frac):
                    continue
                t = st.text(i)
                if not t.strip() or key(t) in ex:
                    continue
                buf.append((t, st.lang_of(i)))
                if len(buf) == self.chunk:
                    yield buf
                    buf = []
        if buf:
            yield buf

    def chunks(self, job):
        """-> (texts, labels int8, clean langs) per chunk."""
        from . import dataset, generators

        for c, clean in enumerate(self._clean(job)):
            rng = random.Random(f"{self.cfg['seed']}:bigfit:{job['id']}:{c}")
            own = rng.sample(clean, min(len(clean), 1500))
            ctx = dataset.build_context(rng, own + self.ctx_rows)
            texts, langs, bf = [], [], self.bench
            for t, lang in clean:
                if self.sa is not None and rng.random() < self.sa.p:
                    t = bf.draw(lambda: self.sa.draw(rng)[0], "standalone")
                elif rng.random() < self.p_aug:
                    raw = t
                    t = bf.draw(
                        lambda: generators.augment(rng, raw)[0],
                        "augmented",
                        tries=5,
                    )
                    t = raw if t is None else t  # raw rows are filtered
                if t is not None:
                    texts.append(t)
                    langs.append(lang)
            n_clean = len(texts)
            for _ in range(len(clean)):
                if self.mix is not None and rng.random() < self.mix.p:
                    t = bf.draw(lambda: self.mix.draw(rng)[0], "real")
                else:
                    t = bf.draw(
                        lambda: dataset.gibberish(rng, ctx)[0], "generated"
                    )
                if t is not None:
                    texts.append(t)
            y = np.zeros(len(texts), np.int8)
            y[n_clean:] = 1
            yield texts, y, langs


# --- models: featurisers and designs ---------------------------------------


class NgramModel:
    kind = "ngram"

    def __init__(self, cfg):
        L = cfg["bigfit"]
        self.bits = sorted(L["bits"])
        self.base = self.bits[-1]
        self.lo, self.hi = L.get("ngram_min", 1), L.get("ngram_max", 5)
        self.mc = L.get("max_chars", 2000)

    def encode(self, texts):
        from .linear import encode_fast

        return encode_fast(texts, self.base, self.lo, self.hi, self.mc)

    def cache_parts(self):
        """What the features depend on, besides the width."""
        return {"enc": [self.lo, self.hi, self.mc]}

    def reference(self, text):
        from .linear import buckets

        return buckets(text, self.base, self.lo, self.hi, self.mc)

    def count_specs(self):
        """name -> (index map, dim) counted in pass 1."""
        return {
            f"bits{b}": (self._mask(b), 1 << b, b == self.base)
            for b in self.bits
        }

    def _mask(self, b):
        m = (1 << b) - 1
        return lambda idx: idx.astype(np.int64) & m

    def design(self, v):
        """variant -> (index map, dim, counts from the pass-1 counts)."""
        b = v["bits"]
        return self._mask(b), 1 << b, (lambda c: c[f"bits{b}"])


class SubwordModel:
    kind = "subword"

    def __init__(self, cfg, tok_name, edges):
        from .subword import Featuriser

        B = cfg["bigfit"]
        self.tok_name = tok_name
        self.tok_cfg = B["tokenizers"][tok_name]
        self.base = int(B.get("pair_bits_base", 20))
        self.pbs = sorted(
            {v["pair_bits"] for v in B["variants"].values() if v["pair_bits"]}
            | {self.base}
        )
        self.mc = B.get("max_chars", 2000)
        self.edges = edges
        self.f = Featuriser(
            resolve(self.tok_cfg["path"]), self.base, *edges, mc=self.mc
        )
        self.p0 = self.f.p0
        self.n_shape = len(edges[0]) + len(edges[1]) + 2

    def encode(self, texts):
        return self.f.encode(texts)

    def cache_parts(self):
        """What the features depend on, besides pair_bits and shape."""
        with open(resolve(self.tok_cfg["path"]), "rb") as f:
            tok = hashlib.sha256(f.read()).hexdigest()
        return {"tokenizer": tok, "edges": self.edges, "max_chars": self.mc}

    def reference(self, text):
        return self.f.reference(text)

    def _map(self, pb, shape):
        from .subword import derive_index

        return lambda idx: derive_index(idx, self.p0, self.base, pb, shape)

    def count_specs(self):
        return {
            f"pb{pb}": (
                self._map(pb, True),
                self.p0 + (1 << pb) + self.n_shape,
                pb == self.base,
            )
            for pb in self.pbs
        }

    def design(self, v):
        pb, shape, p0 = v["pair_bits"], v["shape"], self.p0
        dim = p0 + (1 << pb) + (self.n_shape if shape else 0)

        def counts(c):
            src = c[f"pb{pb or self.base}"]
            s0 = p0 + (1 << (pb or self.base))
            parts = [src[:, :p0]]
            parts.append(src[:, p0:s0] if pb else np.zeros((2, 1), src.dtype))
            if shape:
                parts.append(src[:, s0:])
            return np.concatenate(parts, axis=1)

        return self._map(pb, shape), dim, counts


# --- pass 1: counts and the uniform sample --------------------------------

_G = {}


def _uniq(rows, idx, dim, identity=False):
    """Per-row unique of mapped indices (dropping -1); `identity`: the
    indices are already unique and sorted per row."""
    if identity:
        return rows, idx
    ok = idx >= 0
    key = sorted_unique(rows[ok] * dim + idx[ok])
    return key // dim, key % dim


def _count_worker(args):
    wid, jobs, sample_p = args
    rows_src = _G["rows"]()
    models = {g: fn() for g, fn in _G["models"].items()}
    specs = {g: m.count_specs() for g, m in models.items()}
    counts = {
        g: {k: np.zeros((2, d[1]), np.int64) for k, d in sp.items()}
        for g, sp in specs.items()
    }
    samp = {g: {} for g in models}  # job id -> its sampled rows
    pend = {g: {k: ([], []) for k in sp} for g, sp in specs.items()}

    def flush(g, k):
        d = specs[g][k][1]
        for cls in (0, 1):
            if pend[g][k][cls]:
                counts[g][k][cls] += np.bincount(
                    np.concatenate(pend[g][k][cls]), minlength=d
                )
                pend[g][k][cls].clear()

    stats = {g: collections.Counter() for g in models}
    by_lang = collections.Counter()
    t0, n_rows = time.time(), 0
    for jn, job in enumerate(jobs):
        for c, (texts, y, langs) in enumerate(rows_src.chunks(job)):
            by_lang.update(langs)
            n_rows += len(texts)
            rng = np.random.default_rng([_G["seed"], job["id"], c, 7])
            u = rng.random(len(texts))
            for g, model in models.items():
                lens, idx = model.encode(texts)
                keep = lens > 0
                st = stats[g]
                st["empty"] += int((~keep).sum())
                st["rows"] += int(keep.sum())
                st["positives"] += int(y[keep].sum())
                rows = np.repeat(np.arange(len(lens)), lens)
                for k, (fmap, d, *ident) in specs[g].items():
                    r, f = _uniq(rows, fmap(idx), d, bool(ident and ident[0]))
                    lab = y[r]
                    pend[g][k][1].append(f[lab == 1])
                    pend[g][k][0].append(f[lab == 0])
                    if sum(len(x) for x in pend[g][k][0]) > 50_000_000:
                        flush(g, k)
                pick = keep & (u < sample_p)
                if pick.any():
                    s = samp[g].setdefault(job["id"], ([], [], []))
                    s[0].append(lens[pick])
                    s[1].append(idx[np.repeat(pick, lens)])
                    s[2].append(y[pick])
        print(
            f"  worker {wid}: job {jn + 1}/{len(jobs)} "
            f"({job['source']} {job['lang']}), {n_rows} rows, "
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    for g in models:
        for k in specs[g]:
            flush(g, k)
    out = {}
    for g in models:
        cat = {
            j: tuple(np.concatenate(x) for x in s) for j, s in samp[g].items()
        }
        out[g] = (counts[g], cat, dict(stats[g]))
    return out, dict(by_lang), dict(rows_src.bench.counts)


def save_pass1(d, res, meta):
    """Counts and samples of pass 1 on disk (a rerun resumes)."""
    os.makedirs(d, exist_ok=True)
    done = os.path.join(d, "pass1.json")
    if os.path.exists(done):  # of other settings: void before overwriting
        os.remove(done)
    for g, (counts, (ip, idx, y), stats) in res.items():
        np.savez(os.path.join(d, f"{g}_counts.npz"), **counts)
        np.savez(os.path.join(d, f"{g}_sample.npz"), ip=ip, idx=idx, y=y)
        meta.setdefault("stats", {})[g] = stats
    with open(done, "w") as f:
        json.dump(meta, f)


def load_pass1(d, ckey):
    p = os.path.join(d, "pass1.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        meta = json.load(f)
    if meta["key"] != ckey:
        print(f"pass 1: {d} is of other settings, ignored", flush=True)
        return None
    res = {}
    for g in ckey["groups"]:
        c = np.load(os.path.join(d, f"{g}_counts.npz"))
        z = np.load(os.path.join(d, f"{g}_sample.npz"))
        res[g] = (
            {k: c[k] for k in c.files},
            (z["ip"], z["idx"], z["y"]),
            meta["stats"][g],
        )
    return res, meta


def balance(jobs, n):
    """Jobs split into n lists of about equal rows (longest first)."""
    out, load = [[] for _ in range(n)], [0] * n
    for j in sorted(jobs, key=lambda j: -job_rows(j)):
        k = load.index(min(load))
        out[k].append(j)
        load[k] += job_rows(j) + 0.1 * (j["b"] - j["a"])
    return [o for o in out if o]


def pass1(model_fns, rows_fn, jobs, workers, sample_p, seed):
    """-> ({group: (counts, sample (indptr, idx, y), stats)}, by_lang)."""
    import multiprocessing as mp

    _G.update(models=model_fns, rows=rows_fn, seed=seed)
    parts = balance(jobs, workers)
    with mp.get_context("fork").Pool(len(parts)) as pool:
        res = pool.map(
            _count_worker,
            [(k, p, sample_p) for k, p in enumerate(parts)],
            chunksize=1,
        )
    by_lang, bench = collections.Counter(), collections.Counter()
    for r in res:
        by_lang.update(r[1])
        bench.update(r[2])
    out = {}
    for g in model_fns:
        rs = [r[0][g] for r in res]
        counts = {k: sum(r[0][k] for r in rs) for k in rs[0][0]}
        # in job order: the sample is the same for any number of workers
        by_job = {j: s for r in rs for j, s in r[1].items()}
        lens, idx, y = (
            np.concatenate(
                [np.zeros(0, t)] + [by_job[j][i] for j in sorted(by_job)]
            )
            for i, t in enumerate((np.int32, np.int32, np.int8))
        )
        indptr = np.zeros(len(lens) + 1, np.int64)
        np.cumsum(lens, out=indptr[1:])
        stats = collections.Counter()
        for r in rs:
            stats.update(r[2])
        out[g] = (counts, (indptr, idx, y), dict(stats))
    return out, dict(by_lang), dict(bench)


# --- designs and fits -----------------------------------------------------


def design_matrix(indptr, idx, fmap, dim, block=250_000):
    """CSR of a design: binary features, 1 / sqrt(|F|) per row (built in
    blocks of rows to bound the temporaries)."""
    from scipy import sparse

    n = len(indptr) - 1
    fs, ns = [], []
    for a in range(0, n, block):
        b = min(n, a + block)
        rows = np.repeat(np.arange(b - a), np.diff(indptr[a : b + 1]))
        r, f = _uniq(rows, fmap(idx[indptr[a] : indptr[b]]), dim)
        fs.append(f.astype(np.int32))
        ns.append(np.bincount(r, minlength=b - a))
    f = np.concatenate(fs) if fs else np.zeros(0, np.int32)
    nnz = np.concatenate(ns) if ns else np.zeros(0, np.int64)
    ip = np.zeros(n + 1, np.int64)
    np.cumsum(nnz, out=ip[1:])
    norm = (1.0 / np.sqrt(np.maximum(nnz, 1))).astype(np.float32)
    X = sparse.csr_matrix(
        (np.repeat(norm, nnz), f.astype(np.int32), ip), shape=(n, dim)
    )
    return X


def nb_ratio(c, alpha):
    """log((p / |p|) / (q / |q|)) of per-class counts c (2, dim)."""
    p = alpha + c[1].astype(np.float64)
    q = alpha + c[0].astype(np.float64)
    return np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)


def scale_columns(X, r, chunk=50_000_000):
    for a in range(0, X.nnz, chunk):
        X.data[a : a + chunk] *= r[X.indices[a : a + chunk]]


def f1(y, z):
    from .evaluate import f1_report

    return f1_report(y, (np.asarray(z) >= 0).astype(int))


def _fit_logreg(job):
    g, name, v = job
    from sklearn.linear_model import LogisticRegression

    done = os.path.join(_G["out"], "fits", f"{name}_logreg")
    ckey = _G["fit_keys"][name]
    if os.path.exists(done + ".json"):  # resume
        with open(done + ".json") as f:
            rec = json.load(f)
        if rec.pop("cache_key", None) == ckey:
            z = np.load(done + ".npz")
            print("fit resumed", name, flush=True)
            return name, z["w"], float(z["b"][0]), rec, g
        print(f"fit {name}: saved one is of other settings, ignored")
        os.remove(done + ".json")

    model, S, counts, V = _G["fit"][g]
    B = _G["B"]
    fmap, dim, cfn = model.design(v)
    t0 = time.time()
    X = design_matrix(S[0], S[1], fmap, dim)
    r = nb_ratio(cfn(counts), float(B.get("nb_alpha", 1.0)))
    scale_columns(X, r)
    m = LogisticRegression(
        C=float(B.get("C", 1.0)),
        max_iter=int(B.get("max_iter", 500)),
        tol=float(B.get("tol", 1e-4)),
    )
    m.fit(X, S[2])
    w = m.coef_[0].astype(np.float64) * r
    b = float(m.intercept_[0])
    rec = {
        "variant": name,
        "method": "logreg",
        "rows": int(X.shape[0]),
        "nnz": int(X.nnz),
        "seconds": round(time.time() - t0),
        "n_iter": int(np.max(m.n_iter_)),
        **v,
    }
    rec.update(valid_metrics(V, fmap, dim, w, b))
    print("fitted", json.dumps(rec), flush=True)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    np.savez(done + ".npz", w=w, b=np.array([b]))
    with open(done + ".json", "w") as f:
        json.dump({**rec, "cache_key": ckey}, f)
    return name, w, b, rec, g


def valid_metrics(V, fmap, dim, w, b):
    out = {}
    for k, (indptr, idx, y) in V.items():
        X = design_matrix(indptr, idx, fmap, dim)
        z = X @ w + b
        empty = np.diff(indptr) == 0
        z[empty] = -np.inf  # score 0.0 on a text without features
        m = f1(y, z)
        if k == "valid":
            out.update(m)
        else:
            out[f"{k}_fpr"] = m["fpr"]
    return out


def fit_logreg(G, jobs, B, procs):
    """One LogisticRegression per (group, variant, design) job, in
    parallel processes sharing the samples (fork)."""
    import multiprocessing as mp

    _G.update(fit=G, B=B)
    if procs <= 1 or len(jobs) == 1:
        return [_fit_logreg(j) for j in jobs]
    with mp.get_context("fork").Pool(min(procs, len(jobs))) as pool:
        return pool.map(_fit_logreg, jobs, chunksize=1)


def _encode_worker(args):
    (job,) = args
    model, rows_src = _G["model"](), _G["rows"]()
    out = []
    for texts, y, _langs in rows_src.chunks(job):
        lens, idx = model.encode(texts)
        out.append((lens, idx, y))
    return out


def fit_sgd(model_fn, rows_fn, model, jobs, counts, valid, B, name, v, seed):
    """SGDClassifier(log_loss) via partial_fit over shuffled chunks of a
    second pass over `sgd_rows` rows of the stream."""
    import multiprocessing as mp

    from sklearn.linear_model import SGDClassifier

    _G.update(model=model_fn, rows=rows_fn)
    fmap, dim, cfn = model.design(v)
    r = nb_ratio(cfn(counts), float(B.get("nb_alpha", 1.0)))
    rng = random.Random(f"{seed}:sgd")
    jobs = list(jobs)
    rng.shuffle(jobs)
    total, take = 0, []
    for j in jobs:
        if total >= B["sgd_rows"] / 2:
            break
        take.append(j)
        total += job_rows(j)
    n_rows = 2 * total
    m = SGDClassifier(
        loss="log_loss",
        alpha=float(B.get("sgd_alpha", 1.0 / (B.get("C", 1.0) * n_rows))),
        average=bool(B.get("sgd_average", True)),
        learning_rate=B.get("sgd_learning_rate", "optimal"),
        random_state=0,
    )
    buf, seen, t0 = [], 0, time.time()
    nrng = np.random.default_rng([seed, 11])

    def flush(buf):
        lens = np.concatenate([b[0] for b in buf])
        idx = np.concatenate([b[1] for b in buf])
        y = np.concatenate([b[2] for b in buf])
        keep = lens > 0
        ip = np.zeros(len(lens) + 1, np.int64)
        np.cumsum(lens, out=ip[1:])
        X = design_matrix(ip, idx, fmap, dim)[keep]
        y = y[keep]
        perm = nrng.permutation(len(y))
        X, y = X[perm], y[perm]
        scale_columns(X, r)
        m.partial_fit(X, y, classes=np.array([0, 1]))
        return len(y)

    workers = int(B.get("workers", 4))
    with mp.get_context("fork").Pool(workers) as pool:
        for out in pool.imap_unordered(
            _encode_worker, [(j,) for j in take], chunksize=1
        ):
            buf.extend(out)
            if sum(len(b[0]) for b in buf) >= int(
                B.get("sgd_buffer", 400_000)
            ):
                seen += flush(buf)
                buf = []
                print(
                    f"  sgd: {seen} rows, {time.time() - t0:.0f} s", flush=True
                )
    if buf:
        seen += flush(buf)
    w = m.coef_[0].astype(np.float64) * r
    b = float(m.intercept_[0])
    rec = {
        "variant": name,
        "method": "sgd",
        "rows": seen,
        "seconds": round(time.time() - t0),
        "alpha": float(m.alpha),
        **v,
    }
    rec.update(valid_metrics(valid, fmap, dim, w, b))
    print("fitted", json.dumps(rec), flush=True)
    return name, w, b, rec


# --- test rows ------------------------------------------------------------


def test_rows(cfg, train, test, n, seed):
    """Per core language: n rows of its held-out source and n
    in-distribution rows (lines test_every - 1 mod test_every of its
    training shards, never trained on)."""
    te = int(cfg["bigfit"].get("test_every", 1000))
    rng = random.Random(f"{seed}:bigfit:test")
    out = []
    for lang in CORE_LANGS:
        for kind, group in (
            ("heldout", [s for s in test if s["lang"] == lang]),
            ("indist", [s for s in train if s["lang"] == lang]),
        ):
            cand = []
            for s in group:
                got = []
                with gzip.open(s["path"], "rt", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if kind == "heldout" and i >= 50 * n:
                            break
                        if kind == "indist" and i % te != te - 1:
                            continue
                        t = line.rstrip("\n")
                        if t.strip():
                            got.append((t, s["source"]))
                cand.extend(got)
            for t, src in rng.sample(cand, min(n, len(cand))):
                out.append(
                    {
                        "text": t,
                        "label": 0,
                        "lang": lang,
                        "source": src,
                        "kind": kind,
                    }
                )
    return out


def file_id(path):
    """Cheap identity of an input file: path, size, modification time."""
    st = os.stat(path)
    return [path, st.st_size, st.st_mtime_ns]


def ensure_test_rows(cfg, train, test, bench, out):
    """The path of the test rows: bigfit.test_rows (shared by several
    configs) or RUN/heldout_rows.jsonl, whichever was drawn with this
    config's settings (<path>.key), else drawn now; a shared file of other
    settings is left alone."""
    B = cfg["bigfit"]
    n = int(B.get("test_per_lang", 2000))
    ckey = cache_key(
        seed=cfg["seed"],
        test_every=int(B.get("test_every", 1000)),
        test_per_lang=n,
        shards=[
            [[s["lang"], s["source"], file_id(s["path"])] for s in group]
            for group in (train, test)
        ],
        benchmark=file_id(data_dir(cfg, "exclude_keys.json")),
    )
    own = os.path.join(out, "heldout_rows.jsonl")
    shared = resolve(B.get("test_rows") or own)
    for p in (shared, own):
        if os.path.exists(p) and os.path.exists(p + ".key"):
            with open(p + ".key") as f:
                if f.read() == ckey:
                    return p
    path = own if os.path.exists(shared) else shared
    rows = test_rows(cfg, train, test, n, cfg["seed"])
    rows = bench.rows(rows, "test_rows")
    if os.path.exists(path + ".key"):
        os.remove(path + ".key")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(path + ".key", "w") as f:
        f.write(ckey)
    print(f"test rows: {len(rows)} -> {path}", flush=True)
    return path


# --- ship ---------------------------------------------------------------


def zipped_size(path):
    tmp = path + ".zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path, os.path.basename(path))
    n = os.path.getsize(tmp)
    os.remove(tmp)
    return n


def calibrate_quantise(B, valid, fmap, dim, w, b):
    from .linear import platt, quantise

    ip, idx, vy = valid["valid"]
    Xv = design_matrix(ip, idx, fmap, dim)
    empty = np.diff(ip) == 0
    z = Xv @ w + b
    keep = ~empty
    pa, pb = platt(z[keep], vy[keep])
    w_cal, b_cal = w * pa, b * pa + pb
    q, s, agree, qrec = quantise(
        w_cal,
        b_cal,
        Xv[keep],
        B.get("clip_percentiles", [100, 99.999, 99.99, 99.9]),
    )
    zf = Xv @ w_cal + b_cal
    zq = Xv @ q.astype(np.float64) * s + b_cal
    zf[empty] = zq[empty] = -np.inf
    metrics = {
        "validation_float": f1(vy, zf),
        "validation_int8": f1(vy, zq),
        "int8_agree": agree,
    }
    for k, (ip2, idx2, y2) in valid.items():
        if k == "valid":
            continue
        X2 = design_matrix(ip2, idx2, fmap, dim)
        e2 = np.diff(ip2) == 0
        a = X2 @ w_cal + b_cal
        c = X2 @ q.astype(np.float64) * s + b_cal
        a[e2] = c[e2] = -np.inf
        metrics[k] = {
            "rows": int(len(y2)),
            "fpr_float": float(np.mean(a >= 0)),
            "fpr_int8": float(np.mean(c >= 0)),
            "int8_agree": float(np.mean((a >= 0) == (c >= 0))),
        }
    return q, s, b_cal, {"a": pa, "b": pb}, qrec, metrics, zq


def ship_files(cfg, model, v, q, s, b_cal, extra, out):
    """Write the model files of `model` (variant v) to `out`."""
    os.makedirs(out, exist_ok=True)
    if model.kind == "ngram":
        from .linear import BIN, META

        data = q.tobytes()
        with open(os.path.join(out, BIN), "wb") as f:
            f.write(data)
        meta = {
            "format": 1,
            "bits": v["bits"],
            "ngram_min": model.lo,
            "ngram_max": model.hi,
            "max_chars": model.mc,
            "scale": s,
            "bias": b_cal,
            "sha256": hashlib.sha256(data).hexdigest(),
            **extra,
        }
        with open(os.path.join(out, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        return meta
    from .subword import BIN, META, TOKENIZER

    tok_src = resolve(model.tok_cfg["path"])
    with open(tok_src, encoding="utf-8") as f:
        tj = json.load(f)
    if tj.get("truncation") is None and tj.get("padding") is None:
        shutil.copyfile(tok_src, os.path.join(out, TOKENIZER))
    else:  # no truncation or padding baked in
        tj["truncation"], tj["padding"] = None, None
        with open(os.path.join(out, TOKENIZER), "w", encoding="utf-8") as f:
            json.dump(tj, f, ensure_ascii=False)
    data = q.tobytes() + model.f.single.astype(np.uint8).tobytes()
    with open(os.path.join(out, BIN), "wb") as f:
        f.write(data)
    with open(os.path.join(out, TOKENIZER), "rb") as f:
        tok_hash = hashlib.sha256(f.read()).hexdigest()
    meta = {
        "format": 1,
        "vocab_size": model.p0,
        "pair_bits": v["pair_bits"],
        "shape": bool(v["shape"]),
        "edges_pieces_per_char": [float(x) for x in model.edges[0]],
        "edges_single_share": [float(x) for x in model.edges[1]],
        "max_chars": model.mc,
        "scale": s,
        "bias": b_cal,
        "sha256": {BIN: hashlib.sha256(data).hexdigest(), TOKENIZER: tok_hash},
        "tokenizer_source": {
            k: model.tok_cfg[k] for k in ("model_id", "revision", "licence")
        },
        **extra,
    }
    with open(os.path.join(out, META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def reference_check(model, out, rows, zq, k=2000):
    """The package-style scorer on the written files against numpy."""
    if model.kind == "ngram":
        from .linear import Scorer
    else:
        from .subword import Scorer
    sc = Scorer(out)
    k = min(k, len(rows))
    ref = np.array([sc.score(r["text"]) for r in rows[:k]])
    with np.errstate(over="ignore"):
        p = 1 / (1 + np.exp(-zq[:k]))
    return {
        "rows": k,
        "max_abs_diff": float(np.max(np.abs(ref - p))),
        "decisions_equal": float(np.mean((ref >= 0.5) == (p >= 0.5))),
    }


def _seen_worker(args):
    jobs, path = args
    from .subword import load_tokenizer

    tok, rows_src = load_tokenizer(path), _G["rows"]()
    n = np.zeros(tok.get_vocab_size(with_added_tokens=True), np.int64)
    for job in jobs:
        for clean in rows_src._clean(job):
            ids = [
                e.ids
                for e in tok.encode_batch(
                    [t[:2000] for t, _l in clean], add_special_tokens=False
                )
            ]
            n += np.bincount(
                np.fromiter((x for i in ids for x in i), np.int64),
                minlength=len(n),
            )
    return n


def piece_counts(rows_fn, jobs, path, workers):
    """Piece frequencies of `path`'s tokenizer over the clean rows of
    `jobs` (as drawn, before augmentation)."""
    import multiprocessing as mp

    _G.update(rows=rows_fn)
    parts = balance(jobs, workers)
    with mp.get_context("fork").Pool(len(parts)) as pool:
        res = pool.map(_seen_worker, [(p, path) for p in parts], chunksize=1)
    return np.sum(res, axis=0)


RSS_PROBE = """
import os, sys, resource
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer
def rss():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
base = rss()
tok = Tokenizer.from_str(open(sys.argv[1], encoding="utf-8").read())
tok.encode("Hello world, this is a test.", add_special_tokens=False)
print(base, rss())
"""


def tokenizer_rss(path):
    """Resident memory of a fresh process holding the tokenizer (bytes):
    (after importing tokenizers, after loading and one encode)."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-c", RSS_PROBE, path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return {"rss_import": int(out[0]), "rss_loaded": int(out[1])}


def prune_key(cfg, jobs, store_drop):
    """Key of the pruned tokenizers: the prune settings, the source
    tokenizer and what decides the clean rows whose pieces are counted."""
    B, P = cfg["bigfit"], cfg["bigfit"]["prune"]
    with open(resolve(B["tokenizers"][P["from"]]["path"]), "rb") as f:
        tok = hashlib.sha256(f.read()).hexdigest()
    files = {j["path"] for j in jobs if "path" in j}
    files.add(data_dir(cfg, "store", "text.bin"))
    return cache_key(
        source=[P["from"], tok],
        sizes=P["sizes"],
        job_share=float(P.get("job_share", 0.15)),
        seed=cfg["seed"],
        jobs=jobs,
        files=[file_id(p) for p in sorted(files)],
        store_drop=sorted(store_drop),
        test_every=int(B.get("test_every", 1000)),
        standalone_valid=B.get("standalone_valid"),
    )


def prune_step(cfg, rec, rows_fn, jobs, out, workers):
    """bigfit.prune {from, sizes, job_share}: tokenizer.json files kept to
    about `size` pieces each: every single-character, byte-fallback, added
    or special piece, then the most frequent pieces in the clean rows (a
    random job_share of the jobs; ties by Unigram score). Added as
    tokenizers <from>_<size/1000>k; sizes raw and zipped, resident
    memory. Reused from prune.dir (another run's) or this run when their
    prune.json has this config's prune_key; always written to this run."""
    from tokenizers import Tokenizer

    from .subword import prune_vocab

    B, P = cfg["bigfit"], cfg["bigfit"]["prune"]
    src = B["tokenizers"][P["from"]]
    src_path = resolve(src["path"])
    t0 = time.time()
    names = [f"{P['from']}_{size // 1000}k" for size in P["sizes"]]
    ckey = prune_key(cfg, jobs, rec["plan"]["store_sources_left_out"])
    saved = os.path.join(out, "tokenizers", "prune.json")
    for tdir in (resolve(P["dir"]) if P.get("dir") else out, out):
        paths = {
            n: os.path.join(tdir, "tokenizers", n, "tokenizer.json")
            for n in names
        }
        done, p = {}, os.path.join(tdir, "tokenizers", "prune.json")
        if os.path.exists(p):
            with open(p) as f:
                done = json.load(f)
        if done.pop("cache_key", None) != ckey:
            continue
        if not all(os.path.exists(p) for p in paths.values()):
            continue
        rec["prune"] = {k: v for k, v in done.items() if k not in paths}
        rec["prune"]["resumed"] = True
        for n, path in paths.items():
            B["tokenizers"][n] = {
                **src,
                "path": path,
                "model_id": src["model_id"] + f" (pruned, {n})",
            }
            rec["prune"][n] = done[n]
        print("prune (resumed):", json.dumps(rec["prune"]), flush=True)
        return
    if os.path.exists(saved):  # of other settings: void before overwriting
        os.remove(saved)
    rng = random.Random(f"{cfg['seed']}:prune")
    sub = [j for j in jobs if rng.random() < float(P.get("job_share", 0.15))]
    freq = piece_counts(rows_fn, sub or jobs, src_path, workers)
    with open(src_path, encoding="utf-8") as f:
        raw = f.read()
    rec["prune"] = {
        "from": P["from"],
        "jobs": len(sub),
        "rows_counted_pieces": int(freq.sum()),
        "pieces_seen": int((freq > 0).sum()),
        "full": {
            "pieces": int(len(freq)),
            "bytes": os.path.getsize(src_path),
            "zipped": zipped_size(src_path),
            **tokenizer_rss(src_path),
        },
    }
    for size in P["sizes"]:
        tj = json.loads(raw)
        score = np.array([sc for _p, sc in tj["model"]["vocab"]])
        order = np.lexsort((-score, -freq[: len(score)]))
        old = prune_vocab(tj, None, top=size, order=order)
        name = f"{P['from']}_{size // 1000}k"
        d = os.path.join(out, "tokenizers", name)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "tokenizer.json")
        Tokenizer.from_str(json.dumps(tj, ensure_ascii=False)).save(path)
        B["tokenizers"][name] = {
            **src,
            "path": path,
            "model_id": src["model_id"] + f" (pruned to {len(old)} pieces)",
        }
        rec["prune"][name] = {
            "pieces": int(len(old)),
            "covered_share": float(freq[old].sum() / max(1, freq.sum())),
            "bytes": os.path.getsize(path),
            "zipped": zipped_size(path),
            **tokenizer_rss(path),
        }
    rec["prune"]["seconds"] = round(time.time() - t0)
    with open(saved, "w") as f:
        json.dump({**rec["prune"], "cache_key": ckey}, f, indent=1)
    print("prune:", json.dumps(rec["prune"]), flush=True)


def check_encoder(model, texts):
    """The batch encoder against the reference feature function."""
    lens, idx = model.encode(texts)
    a, bad = 0, 0
    for t, n in zip(texts, lens):
        ref = model.reference(t)
        if list(idx[a : a + n]) != list(ref):
            bad += 1
        a += n
    return {"rows": len(texts), "mismatches": bad}


# --- main -----------------------------------------------------------------


def shape_edges(model_fn_q, texts, n_edges):
    """Quantile edges of q1 and q2 over sample texts (clean + positives)."""
    q1, q2 = model_fn_q(texts)
    out = []
    for q in (q1, q2):
        q = q[~np.isnan(q)]
        e = np.quantile(q, np.arange(1, n_edges + 1) / (n_edges + 1))
        out.append(sorted({round(float(x), 4) for x in e}))
    return out


def valid_sets(cfg, bench=None):
    """Validation rows (and the short-token slice) for fit selection and
    calibration, benchmark texts removed (`bench`: BenchmarkFilter)."""
    from .evaluate import read_valid

    out = {"valid": read_valid(cfg)}
    p = cfg["bigfit"].get("standalone_valid")
    if p:
        with open(resolve(p), encoding="utf-8") as f:
            out["standalone"] = [json.loads(x) for x in f]
    if bench is not None:
        out = {k: bench.rows(v, k) for k, v in out.items()}
    return out


def exclude_keys(cfg, sets):
    """Keys of the texts no clean training row may equal: those corpus.py
    excludes (validation set, held-out store, real checks, whole and by
    sentence) and the clean rows of `sets` (the short-token slice)."""
    from .build_data import key
    from .corpus import validation_keys

    keys = validation_keys(cfg, None)
    keys.update(
        key(r["text"]) for rs in sets.values() for r in rs if r["label"] == 0
    )
    return keys


def cache_keys(cfg, jobs, models, groups, mix, sa, store_drop, sample_p):
    """-> (pass-1 key per group, fit key per variant): hashes of what the
    drawn rows, the features and, for a fit, its settings depend on."""
    B = cfg["bigfit"]
    rows = cache_key(
        seed=cfg["seed"],
        jobs=jobs,
        data=data_dir(cfg),
        p_augment=cfg["train"]["p_augment"],
        real=mix,
        standalone=sa,
        store_drop=sorted(store_drop),
        test_every=int(B.get("test_every", 1000)),
        chunk_rows=int(B.get("chunk_rows", 50_000)),
        ctx_store_rows=int(B.get("ctx_store_rows", 1500)),
        standalone_valid=B.get("standalone_valid"),
        sample_p=sample_p,
    )
    pass1_keys, fit_keys = {}, {}
    for g, model in models.items():
        parts = {"rows": rows, **model.cache_parts()}
        pass1_keys[g] = cache_key(
            **parts, base=model.base, counts=sorted(model.count_specs())
        )
        for name, v in groups[g][1].items():
            fit_keys[name] = cache_key(
                **parts,
                variant=v,
                nb_alpha=float(B.get("nb_alpha", 1.0)),
                C=float(B.get("C", 1.0)),
                max_iter=int(B.get("max_iter", 500)),
                tol=float(B.get("tol", 1e-4)),
            )
    return pass1_keys, fit_keys


def encode_sets(model, sets):
    out = {}
    for k, rows in sets.items():
        lens, idx = model.encode([r["text"] for r in rows])
        ip = np.zeros(len(lens) + 1, np.int64)
        np.cumsum(lens, out=ip[1:])
        out[k] = (ip, idx, np.array([r["label"] for r in rows], np.int8))
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.bigfit")
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="key=value")
    ap.add_argument(
        "--reship",
        metavar="VARIANT",
        help="ship another fitted variant of a finished run (RUN/fits)",
    )
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.reship:
        reship(cfg, a.reship)
    else:
        run(cfg)


def reship(cfg, variant):
    """Calibrate, quantise and write a saved fit of a finished run."""
    B, out = cfg["bigfit"], run_dir(cfg)
    with open(os.path.join(out, "bigfit.json")) as f:
        rec = json.load(f)
    B["ship"] = variant
    for name in rec.get("prune") or {}:
        d = os.path.join(out, "tokenizers", name, "tokenizer.json")
        if os.path.exists(d):
            src = B["tokenizers"][B["prune"]["from"]]
            B["tokenizers"][name] = {
                **src,
                "path": d,
                "model_id": src["model_id"]
                + f" (pruned to {rec['prune'][name]['pieces']} pieces)",
            }
    sets = valid_sets(cfg, BenchmarkFilter(cfg))
    results = {}
    for r in rec["fits"]:
        v = B["variants"][r["variant"]]
        g = "ngram" if B["model"] == "ngram" else v["tokenizer"]
        if ("_counts", g) not in results:
            model = (
                NgramModel(cfg)
                if B["model"] == "ngram"
                else SubwordModel(cfg, g, rec["edges"][g])
            )
            results[("_counts", g)] = (model, None, encode_sets(model, sets))
        z = np.load(
            os.path.join(out, "fits", f"{r['variant']}_{r['method']}.npz")
        )
        results[(r["variant"], r["method"])] = (g, z["w"], float(z["b"][0]))
    choose_and_ship(cfg, rec, results, sets, out)
    with open(os.path.join(out, "bigfit.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)


def run(cfg):
    from . import dataset
    from .standalone import ensure_tables

    B = cfg["bigfit"]
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    W = int(B.get("workers", 4))
    t_start = time.time()
    rec = {"config": B, "fits": []}
    bench = BenchmarkFilter(cfg)

    train, test, info = shards(cfg)
    fill_rows(train + test, W)
    store = dataset.Store(data_dir(cfg, "store"))
    store_drop = set()
    for lang, sid in info["heldout"].items():
        # store rows from the family of a held-out source: Wikipedia of
        # that language, or e.g. fineweb_edu when fineweb is held out
        # (romanised *_latn sets are other languages and stay)
        if "wiki" in sid:
            store_drop.add(f"wiki_{lang}")
        for name in store.vocab["source"]:
            if name.startswith(sid + "_") and not name.endswith("_latn"):
                store_drop.add(name)
    jobs = plan_jobs(cfg, train, len(store))
    n_clean = int(sum(job_rows(j) for j in jobs))
    info.update(
        train_shards=len(train),
        heldout_shards=len(test),
        jobs=len(jobs),
        planned_clean_rows=n_clean,
        store_sources_left_out=sorted(store_drop),
    )
    rec["plan"] = info
    print("plan:", json.dumps(info), flush=True)

    # test rows shared by every model (held-out source, in-distribution)
    rec["test_rows"] = ensure_test_rows(cfg, train, test, bench, out)

    sets = valid_sets(cfg, bench)
    rec["benchmark_filter"] = {
        "keys": len(bench.keys),
        "where": "bigfit.BenchmarkFilter",
        "valid_and_test": dict(bench.counts),
    }
    exclude = exclude_keys(cfg, sets)
    shares, mix = dataset.real_mix(
        data_dir(cfg, "positives"), cfg["train"].get("real") or {}, n_clean, 2
    )
    sa = ensure_tables(cfg, W)
    rec["positives"] = shares
    rows_fn = lambda: Rows(cfg, exclude, mix, sa, store_drop)  # noqa: E731
    sample_p = min(1.0, B["sample_rows"] / max(1, 2 * n_clean))
    if B["model"] == "subword" and B.get("prune"):
        prune_step(cfg, rec, rows_fn, jobs, out, W)

    if B["model"] == "ngram":
        groups = {"ngram": (lambda: NgramModel(cfg), B["variants"])}
    else:
        groups = {}
        for tname in B["tokenizers"]:
            vs = {
                k: v
                for k, v in B["variants"].items()
                if v["tokenizer"] == tname
            }
            if vs:
                groups[tname] = (tname, vs)

    # shape edges per tokenizer from a sample of chunks
    edges = {}
    if B["model"] == "subword":
        from .subword import Featuriser

        rng = random.Random(f"{cfg['seed']}:edges")
        rsrc = rows_fn()
        texts = []
        for j in rng.sample(jobs, min(len(jobs), 40)):
            jj = dict(j, b=min(j["b"], j["a"] + 3000))
            for tx, _y, _l in rsrc.chunks(jj):
                texts.extend(tx)
        for tname in groups:
            f = Featuriser(
                resolve(B["tokenizers"][tname]["path"]),
                0,
                [],
                [],
                B.get("max_chars", 2000),
            )
            edges[tname] = shape_edges(
                f.shape_q, texts, int(B.get("n_edges", 15))
            )
            print(f"edges {tname}: {edges[tname]}", flush=True)
        rec["edges"] = edges

    model_fns = {}
    for g, (mk, _vs) in groups.items():
        if B["model"] == "ngram":
            model_fns[g] = mk
        else:
            model_fns[g] = (
                lambda t: (lambda: SubwordModel(cfg, t, edges[t]))
            )(mk)
    models = {g: fn() for g, fn in model_fns.items()}
    texts = next(rows_fn().chunks(jobs[len(jobs) // 2]))[0][:3000]
    rec["encoder_check"] = {}
    for g, model in models.items():
        rec["encoder_check"][g] = check_encoder(model, texts)
        print(f"encoder check {g}:", rec["encoder_check"][g], flush=True)
        if rec["encoder_check"][g]["mismatches"]:
            raise SystemExit("batch encoder disagrees with the reference")
    t0 = time.time()
    cache = os.path.join(out, "pass1")
    pass1_keys, fit_keys = cache_keys(
        cfg, jobs, models, groups, mix, sa, store_drop, sample_p
    )
    ckey = {"groups": pass1_keys}
    res = load_pass1(cache, ckey)
    if res is None:
        res, by_lang, bench = pass1(
            model_fns, rows_fn, jobs, W, sample_p, cfg["seed"]
        )
        meta = {
            "key": ckey,
            "bench": bench,
            "seconds": round(time.time() - t0),
            "clean_rows_by_lang": by_lang,
        }
        save_pass1(cache, res, meta)
    else:
        res, meta = res
        print("pass 1: resumed from", cache, flush=True)
    rec["benchmark_filter"]["pass1"] = meta["bench"]
    rec["pass1"] = {
        "seconds": meta["seconds"],
        "clean_rows_by_lang": meta["clean_rows_by_lang"],
        "clean_rows": sum(meta["clean_rows_by_lang"].values()),
        "models": {
            g: {**r[2], "sample_rows": int(len(r[1][2]))}
            for g, r in res.items()
        },
    }
    print("pass 1:", json.dumps(rec["pass1"]), flush=True)
    G = {}
    for g, model in models.items():
        counts, sample, _stats = res[g]
        G[g] = (model, sample, counts, encode_sets(model, sets))
    del res
    jobs_fit = [
        (g, k, v) for g, (_m, vs) in groups.items() for k, v in vs.items()
    ]
    _G.update(out=out, fit_keys=fit_keys)
    fits = fit_logreg(G, jobs_fit, B, int(B.get("fit_workers", W)))
    cmp_v = B.get("compare_methods")
    for g, (_mk, vs) in groups.items():
        if cmp_v in vs:
            model, _s, counts, valid = G[g]
            fits.append(
                fit_sgd(
                    model_fns[g],
                    rows_fn,
                    model,
                    jobs,
                    counts,
                    valid,
                    B,
                    cmp_v,
                    vs[cmp_v],
                    cfg["seed"],
                )
                + (g,)
            )
    os.makedirs(os.path.join(out, "fits"), exist_ok=True)
    results = {}
    for name, w, b, r, g in fits:
        rec["fits"].append(r)
        results[(name, r["method"])] = (g, w, b)
        np.savez(
            os.path.join(out, "fits", f"{name}_{r['method']}.npz"),
            w=w,
            b=np.array([b]),
        )
    for g, (model, _s, counts, valid) in G.items():
        results[("_counts", g)] = (model, counts, valid)
    with open(os.path.join(out, "bigfit.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)
    choose_and_ship(cfg, rec, results, sets, out)
    rec["seconds"] = round(time.time() - t_start)
    with open(os.path.join(out, "bigfit.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)


def choose_and_ship(cfg, rec, results, sets, out):
    B = cfg["bigfit"]
    fits = rec["fits"]
    cmp_v = B.get("compare_methods")
    method = "logreg"
    if cmp_v:
        f = {r["method"]: r["f1"] for r in fits if r["variant"] == cmp_v}
        if f.get("sgd", -1) > f.get("logreg", -1):
            method = "sgd"
        rec["method_choice"] = {"variant": cmp_v, "f1": f, "chosen": method}
    pool = [r for r in fits if r["method"] == "logreg"]
    if method == "sgd":
        pool = [r for r in fits if r["method"] == "sgd"] or pool

    def dim(r):
        g = results[(r["variant"], r["method"])][0]
        return results[("_counts", g)][0].design(B["variants"][r["variant"]])[
            1
        ]

    for r in fits:
        r["weights"] = int(dim(r))
    ship = B.get("ship")
    if not ship:  # the smallest within f1_tolerance of the best
        best = max(r["f1"] for r in pool)
        tol = float(B.get("f1_tolerance", 0.003))
        ok = [r for r in pool if r["f1"] >= best - tol]
        ship = min(ok, key=lambda r: (r["weights"], -r["f1"]))["variant"]
    rec["ship_rule"] = (
        "configured" if B.get("ship") else "smallest within f1_tolerance"
    )
    r = next(x for x in pool if x["variant"] == ship)
    g, w, b = results[(ship, r["method"])]
    model, counts, valid = results[("_counts", g)]
    v = B["variants"][ship]
    fmap, dim, _c = model.design(v)
    q, s, b_cal, pl, qrec, metrics, zq = calibrate_quantise(
        B, valid, fmap, dim, w, b
    )
    metrics["fits"] = fits
    extra = {
        "training": {
            "variant": ship,
            "method": r["method"],
            "C": float(B.get("C", 1.0)),
            "nb_alpha": float(B.get("nb_alpha", 1.0)),
            "seed": cfg["seed"],
            "platt": pl,
            "quantisation": qrec,
            "nonzero_weights": int(np.count_nonzero(q)),
            "pass1": rec["pass1"],
            "positives": rec["positives"],
            "corpus": rec["plan"],
        },
        "metrics": metrics,
    }
    meta = ship_files(cfg, model, v, q, s, b_cal, extra, out)
    chk = reference_check(model, out, sets["valid"], zq)
    meta["metrics"]["reference_check"] = chk
    from .linear import META as NMETA
    from .subword import META as SMETA

    with open(
        os.path.join(out, NMETA if model.kind == "ngram" else SMETA), "w"
    ) as f:
        json.dump(meta, f, indent=1)
    rec["shipped"] = {
        "variant": ship,
        "method": r["method"],
        "int8_agree": metrics["int8_agree"],
        "validation_int8": metrics["validation_int8"],
        "reference_check": chk,
    }
    print("shipped:", json.dumps(rec["shipped"]), flush=True)
    if metrics["int8_agree"] < float(B.get("min_agree", 0.995)):
        raise SystemExit("int8 gate failed")
    if chk["max_abs_diff"] > 1e-6:
        raise SystemExit("the reference scorer disagrees with numpy")


if __name__ == "__main__":
    main()
