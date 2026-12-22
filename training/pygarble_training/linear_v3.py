"""Linear v3: the n-gram classifier of LINEAR-CONTRACT.md on the large clean
corpus (corpus.py), fitted out of core.

  python -m pygarble_training.linear_v3 CONFIG [--set key=value ...]
  python -m pygarble_training.linear_v3 CONFIG --compare   # v1, v2, v3

Chunks. The corpus training rows (every shard's train.npy, shuffled) are
cut into K chunks of about linear.chunk_clean clean rows; chunk k takes the
k-th slice of every shard, so each chunk is a uniform mix of the corpus.
Each chunk adds rows of the v1/v2 clean store (DATA/store: informal text,
short answers, hard negatives, romanised sets; linear.store_share of clean
rows) and standalone frequent-token rows (standalone.py, v2's tables;
train.standalone.share of clean rows); half of the corpus and store rows
are augmented (generators.augment). Positives: one per clean row, of the
same language (a generator context per language from the chunk's own
rows; languages with few rows share one, which also gives the
Latin-script languages their rows for mojibake), a real positive
(DATA/positives) with the probability dataset.real_mix gives for this
volume under train.real's caps. Rows are shuffled and written once, with
their own seed, to linear.chunk_dir/<key>. Chunks, counts, pilot and fits
are resumed from directories named by a hash of the settings they depend
on (cache_key), so a changed setting never reuses them.

Pass 1 (linear.workers processes): every chunk is built and written, its
buckets computed (linear.bucket_matrix at the widest width, lower widths by
masking) and the per-bucket class counts accumulated: rows of each class
containing the bucket, exact, at every width of linear.bits. NB-SVM ratio
r = log((p / |p|) / (q / |q|)), smoothing linear.nb_alpha.

Pass 2: SGDClassifier (log loss, L2, averaged) via partial_fit over the
chunks in a shuffled order, one fitter process per width on features
1 / sqrt(|S|) * r; featuriser processes write each chunk's buckets to
linear.shm_dir, at most sgd.window chunks ahead. alpha = c / rows; c from
a pilot on the first sgd.pilot_chunks chunks at sgd.pilot_bits (best
validation F1). The ratio is folded into the weights. Of the widths the
smallest within linear.f1_tolerance of the best validation F1 is shipped;
then one Platt fit, int8, the agreement gate and the reference check as in
linear.py. Writes RUN/ngram_classifier.{bin,json}, RUN/fit.json (plan,
counts, pilot, every fit), RUN/shares.json.

--compare: v1 (runs/linear), v2 (runs/linear_v2) and this run on the
validation set, the short-token slice (RUN/valid_standalone.jsonl) and the
corpus checks (CORPUS/eval: per core language, rows of the held-out source
and in-distribution rows of the training sources) -> RUN/compare.json.
"""

import argparse
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import random
import shutil
import threading
import time
import zlib

import numpy as np

from . import (
    CORE_LANGS,
    cache_key,
    data_dir,
    load_config,
    resolve,
    run_dir,
)
from .linear import BIN, FORMAT, Scorer, f1, platt, quantise, write_meta
from .ngram_fast import bucket_matrix, lower_bits

# --- plan and chunks -----------------------------------------------------


def make_plan(cfg):
    L, c = cfg["linear"], cfg["corpus"]
    root = resolve(c["dir"])
    with open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    shards = []
    for s in man["sources"]:
        p = os.path.join(root, "shards", s["id"], "train.npy")
        if s["use"] == "train" and not s["dropped"] and os.path.exists(p):
            n = len(np.load(p, mmap_mode="r"))
            shards.append(
                {"id": s["id"], "lang": s["lang"], "genre": s["genre"], "n": n}
            )
    # optional cap per language (linear.max_rows_per_lang: {default: N,
    # lang: N or null}): the first rows of each shard's shuffled train.npy,
    # every source of the language scaled alike
    caps = L.get("max_rows_per_lang") or {}
    by_lang = collections.Counter()
    for s in shards:
        by_lang[s["lang"]] += s["n"]
    for s in shards:
        cap = caps.get(s["lang"], caps.get("default"))
        if cap and by_lang[s["lang"]] > cap:
            s["n"] = int(s["n"] * cap / by_lang[s["lang"]])
    n_corpus = sum(s["n"] for s in shards)
    sa_share = (cfg["train"].get("standalone") or {}).get("share", 0.0)
    st_share = L.get("store_share", 0.1)
    n_clean = n_corpus / max(1e-9, 1 - sa_share - st_share)
    K = max(1, math.ceil(n_clean / L.get("chunk_clean", 50000)))
    order = list(range(K))
    random.Random(f"{cfg['seed']}:v3:order").shuffle(order)
    return {
        "corpus": root,
        "shards": shards,
        "chunks": K,
        "rows_corpus": n_corpus,
        "store_per_chunk": round(st_share * n_clean / K),
        "standalone_per_chunk": round(sa_share * n_clean / K),
        "rows_clean": round(n_clean),
        "order": order,
    }


_W = {}


def _init(cfg, plan, mix, sa):
    from . import dataset
    from .corpus import Shard
    from .standalone import Standalone

    _W.update(
        cfg=cfg,
        plan=plan,
        shards=[
            (
                s,
                Shard(os.path.join(plan["corpus"], "shards", s["id"])),
                np.load(
                    os.path.join(
                        plan["corpus"], "shards", s["id"], "train.npy"
                    ),
                    mmap_mode="r",
                ),
            )
            for s in plan["shards"]
        ],
        store=dataset.Store(data_dir(cfg, "store")),
        mix=dataset.RealMix(mix) if mix else None,
        sa=Standalone(sa["path"], sa["p"]) if sa else None,
        excluded=excluded_keys(cfg),
    )


def excluded_keys(cfg):
    """The benchmark keys of the data build (DATA/exclude_keys.json) and
    of the corpus (CORPUS/bench_keys.npy): no drawn row may equal one."""
    with open(data_dir(cfg, "exclude_keys.json")) as f:
        keys = set(json.load(f))
    p = os.path.join(resolve(cfg["corpus"]["dir"]), "bench_keys.npy")
    if os.path.exists(p):
        keys.update(np.load(p).tolist())
    return keys


def _redraw(draw, excluded, redrawn, kind, tries=20):
    """draw() until its text's normalised key (build_data.key) is not a
    benchmark text; every rejected draw is counted under `kind`. None if
    every try matched."""
    from .build_data import key

    for _ in range(tries):
        out = draw()
        if key(out[0]) not in excluded:
            return out
        redrawn[kind] += 1
    return None


def chunk_key(cfg, plan, mix, sa):
    """Key of the chunk files: everything their rows depend on."""
    return cache_key(
        seed=cfg["seed"],
        plan={k: v for k, v in plan.items() if k != "order"},
        data=data_dir(cfg),
        p_augment=cfg["train"]["p_augment"],
        real=mix,
        standalone=sa,
    )


def chunk_path(cfg, k):
    return os.path.join(resolve(cfg["linear"]["chunk_dir"]), f"{k:05d}.pkl")


def build_chunk(k):
    """The rows of chunk k: [(text, label, lang, tag)] and the count of
    drawn rows (augmented, standalone, generated, real) redrawn because
    they equal a benchmark text."""
    from . import generators

    cfg, plan = _W["cfg"], _W["plan"]
    K = plan["chunks"]
    rng = random.Random(f"{cfg['seed']}:v3:chunk:{k}")
    clean = []  # (text, lang, tag)
    for s, sh, ids in _W["shards"]:
        a, b = s["n"] * k // K, s["n"] * (k + 1) // K
        for i in ids[a:b]:
            clean.append((sh.text(int(i)), s["lang"], "corpus:" + s["genre"]))
    store = _W["store"]
    for _ in range(plan["store_per_chunk"]):
        i = rng.randrange(len(store))
        clean.append((store.text(i), store.lang_of(i), "store"))
    by_lang = collections.defaultdict(list)
    for t, lang, _tag in clean:
        by_lang[lang].append(t)
    p_aug = cfg["train"]["p_augment"]
    excl, redrawn = _W["excluded"], collections.Counter()
    rows = []
    for t, lang, tag in clean:
        if rng.random() < p_aug:
            got = _redraw(
                lambda: generators.augment(rng, t), excl, redrawn, "augmented"
            )
            if got is not None:  # else the row stays unaugmented
                t, tag = got[0], f"{tag}+{got[1].split('+')[0]}"
        rows.append((t, 0, lang, tag))
    if _W["sa"] is not None:
        for _ in range(plan["standalone_per_chunk"]):
            got = _redraw(
                lambda: _W["sa"].draw(rng), excl, redrawn, "standalone"
            )
            if got is not None:
                rows.append((got[0], 0, got[2], got[1]))
    # positives: as many as clean rows, language by language
    counts = collections.Counter(r[2] for r in rows)
    ctxs, small = {}, []
    for lang in sorted(by_lang):
        ts = by_lang[lang]
        if len(ts) >= 30 and lang not in generators.NOT_LANGS:
            pick = rng.sample(ts, min(300, len(ts)))
            ctxs[lang] = generators.build_context(
                rng, [(t, lang) for t in pick]
            )
        else:
            small += [(t, lang) for t in ts[:50]]
    every = [(t, lang) for lang in sorted(by_lang) for t in by_lang[lang][:20]]
    mixed = generators.build_context(rng, small + every)
    for ctx in ctxs.values():
        ctx.shared = mixed
    mix = _W["mix"]
    for lang in sorted(counts):
        ctx = ctxs.get(lang, mixed)
        for _ in range(counts[lang]):
            if mix is not None and mix.sources and rng.random() < mix.p:
                got = _redraw(lambda: mix.draw(rng), excl, redrawn, "real")
                if got is not None:
                    rows.append((got[0], 1, lang, got[1]))
                continue
            got = _redraw(
                lambda: generators.gibberish(rng, ctx),
                excl,
                redrawn,
                "generated",
            )
            if got is not None:
                t, gen, g_lang = got
                rows.append((t, 1, g_lang if lang not in ctxs else lang, gen))
    rng.shuffle(rows)
    return rows, redrawn


def write_chunk(path, rows, redrawn):
    data = [r[0].encode("utf-8", "surrogatepass") for r in rows]
    off = np.zeros(len(data) + 1, np.int64)
    np.cumsum([len(d) for d in data], out=off[1:])
    langs = sorted({r[2] for r in rows})
    tags = sorted({r[3] for r in rows})
    li, ti = {x: i for i, x in enumerate(langs)}, {
        x: i for i, x in enumerate(tags)
    }
    rec = {
        "z": zlib.compress(b"".join(data), 1),
        "off": off,
        "y": np.array([r[1] for r in rows], np.int8),
        "lang": np.array([li[r[2]] for r in rows], np.uint16),
        "langs": langs,
        "tag": np.array([ti[r[3]] for r in rows], np.uint16),
        "tags": tags,
        "redrawn": dict(redrawn),
    }
    with open(path + ".part", "wb") as f:
        pickle.dump(rec, f, protocol=5)
    os.replace(path + ".part", path)


def read_chunk(path):
    with open(path, "rb") as f:
        rec = pickle.load(f)
    raw, off = zlib.decompress(rec["z"]), rec["off"]
    texts = [
        raw[off[i] : off[i + 1]].decode("utf-8", "surrogatepass")
        for i in range(len(off) - 1)
    ]
    return texts, rec


def features(cfg, texts, widths=None):
    """{bits: CSR of bucket sets} at every width of `widths` (default
    linear.bits): the widest computed, the others by masking."""
    L = cfg["linear"]
    bits = sorted(widths or L["bits"])
    enc = (L["ngram_min"], L["ngram_max"], L["max_chars"])
    out = {bits[-1]: bucket_matrix(texts, bits[-1], *enc)}
    for b in bits[:-1]:
        out[b] = lower_bits(out[bits[-1]], b)
    return out


def _pass1_worker(w, n_workers, cfg, plan, mix, sa, out_dir, progress):
    _init(cfg, plan, mix, sa)
    bits = sorted(cfg["linear"]["bits"])
    counts = {b: np.zeros((2, 1 << b), np.int64) for b in bits}
    tags = collections.Counter()
    langs = collections.Counter()
    redrawn = collections.Counter()
    for k in range(w, plan["chunks"], n_workers):
        path = chunk_path(cfg, k)
        if not os.path.exists(path):
            write_chunk(path, *build_chunk(k))
        texts, rec = read_chunk(path)
        y = rec["y"].astype(bool)
        redrawn.update(rec.get("redrawn", {}))
        for i, n in zip(*np.unique(rec["tag"], return_counts=True)):
            tags[rec["tags"][i]] += int(n)
        for i, n in zip(*np.unique(rec["lang"][y], return_counts=True)):
            langs["pos:" + rec["langs"][i]] += int(n)
        for i, n in zip(*np.unique(rec["lang"][~y], return_counts=True)):
            langs["clean:" + rec["langs"][i]] += int(n)
        for b, X in features(cfg, texts).items():
            pos = np.repeat(y, np.diff(X.indptr))
            counts[b][1] += np.bincount(X.indices[pos], minlength=1 << b)
            counts[b][0] += np.bincount(X.indices[~pos], minlength=1 << b)
        progress.put(k)
    np.savez(
        os.path.join(out_dir, f"counts_{w}.npz"),
        **{str(b): v for b, v in counts.items()},
    )
    with open(os.path.join(out_dir, f"tags_{w}.json"), "w") as f:
        json.dump({"tags": tags, "langs": langs, "redrawn": redrawn}, f)


def pass1(cfg, plan, mix, sa, out_dir):
    """Chunks written; -> ({bits: counts (2, 2**bits)}, tags, langs)."""
    os.makedirs(resolve(cfg["linear"]["chunk_dir"]), exist_ok=True)
    n = cfg["linear"].get("workers", 8)
    ctx = mp.get_context("fork")
    progress = ctx.Queue()
    procs = [
        ctx.Process(
            target=_pass1_worker,
            args=(w, n, cfg, plan, mix, sa, out_dir, progress),
        )
        for w in range(n)
    ]
    for p in procs:
        p.start()
    t0, done = time.time(), 0
    while done < plan["chunks"]:
        try:
            progress.get(timeout=30)
            done += 1
            if done % 50 == 0 or done == plan["chunks"]:
                print(
                    f"pass 1: {done}/{plan['chunks']} chunks, "
                    f"{time.time() - t0:.0f} s",
                    flush=True,
                )
        except queue.Empty:
            if any(p.exitcode not in (None, 0) for p in procs):
                raise SystemExit("pass 1: a worker failed")
    for p in procs:
        p.join()
        if p.exitcode:
            raise SystemExit("pass 1: a worker failed")
    bits = sorted(cfg["linear"]["bits"])
    counts = {b: np.zeros((2, 1 << b), np.int64) for b in bits}
    tags, langs = collections.Counter(), collections.Counter()
    redrawn = collections.Counter()
    for w in range(n):
        with np.load(os.path.join(out_dir, f"counts_{w}.npz")) as z:
            for b in bits:
                counts[b] += z[str(b)]
        with open(os.path.join(out_dir, f"tags_{w}.json")) as f:
            t = json.load(f)
        tags.update(t["tags"])
        langs.update(t["langs"])
        redrawn.update(t["redrawn"])
    return counts, tags, langs, redrawn


def nb_ratio_counts(cnt, alpha):
    p = alpha + cnt[1].astype(np.float64)
    q = alpha + cnt[0].astype(np.float64)
    return np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)


# --- pass 2: SGD ---------------------------------------------------------


def _design(indptr, indices, r):
    """CSR of the contract's features scaled by r: r[h] / sqrt(|S|)."""
    from scipy import sparse

    nnz = np.diff(indptr)
    norm = 1.0 / np.sqrt(np.maximum(nnz, 1))
    data = np.repeat(norm, nnz) * r[indices]
    return sparse.csr_matrix((data, indices, indptr), (len(nnz), len(r)))


def _feat_task(job):
    cfg, k, shm, widths = job
    texts, rec = read_chunk(chunk_path(cfg, k))
    arrays = {"y": rec["y"]}
    for b, X in features(cfg, texts, widths).items():
        arrays[f"indptr_{b}"] = X.indptr.astype(np.int64)
        arrays[f"indices_{b}"] = X.indices
    path = os.path.join(shm, f"{k:05d}.npz")
    np.savez(path + ".part.npz", **arrays)
    os.replace(path + ".part.npz", path)
    return k, path


def _fitter(name, bits, alpha, sgd, r_path, valid_path, q_in, q_out, out):
    from sklearn.linear_model import SGDClassifier

    os.environ["OMP_NUM_THREADS"] = "1"
    r = np.load(r_path)
    with np.load(valid_path) as v:
        vy = v["y"]
        Xv = _design(v[f"indptr_{bits}"], v[f"indices_{bits}"], r)
    m = SGDClassifier(
        loss=sgd.get("loss", "log_loss"),
        alpha=alpha,
        average=sgd.get("average", True),
        random_state=0,
    )
    seen, t0, log = 0, time.time(), []
    while True:
        msg = q_in.get()
        if msg is None:
            break
        k, path = msg
        with np.load(path) as z:
            y = z["y"]
            X = _design(z[f"indptr_{bits}"], z[f"indices_{bits}"], r)
        m.partial_fit(X, y, classes=[0, 1])
        seen += 1
        q_out.put((name, k))
        if seen % sgd.get("eval_every", 100) == 0:
            rec = {"chunks": seen, "seconds": round(time.time() - t0)}
            rec.update(f1(vy, Xv @ m.coef_[0] + m.intercept_[0]))
            log.append(rec)
            print(f"fit {name}: {json.dumps(rec)}", flush=True)
    z = Xv @ m.coef_[0] + m.intercept_[0]
    np.savez(out, coef=m.coef_[0], intercept=m.intercept_[0])
    q_out.put(
        (
            "final",
            name,
            {
                "chunks": seen,
                "seconds": round(time.time() - t0),
                "log": log,
                **f1(vy, z),
            },
        )
    )


def run_sgd(cfg, chunks, fits, ratio_paths, valid_path, out_dir):
    """fits: {name: (bits, alpha)}; one fitter process each, fed the
    chunks in order. -> {name: final record}; weights in out_dir."""
    L = cfg["linear"]
    sgd = L.get("sgd", {})
    shm = L.get("shm_dir", "/dev/shm/linear_v3")
    shutil.rmtree(shm, ignore_errors=True)
    os.makedirs(shm)
    ctx = mp.get_context("fork")
    q_out = ctx.Queue()
    qs, procs = {}, []
    for name, (bits, alpha) in fits.items():
        qs[name] = ctx.Queue()
        p = ctx.Process(
            target=_fitter,
            args=(
                name,
                bits,
                alpha,
                sgd,
                ratio_paths[bits],
                valid_path,
                qs[name],
                q_out,
                os.path.join(out_dir, f"sgd_{name}.npz"),
            ),
        )
        p.start()
        procs.append(p)
    widths = sorted({bits for bits, _a in fits.values()})
    window = threading.Semaphore(sgd.get("window", 8))
    left, finals, lock = {}, {}, threading.Lock()
    all_done = threading.Event()

    def drain():
        while len(finals) < len(fits):
            try:
                msg = q_out.get(timeout=60)
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in procs):
                    print("pass 2: a fitter failed", flush=True)
                    os._exit(3)
                continue
            if msg[0] == "final":
                finals[msg[1]] = msg[2]
                continue
            _name, k = msg
            with lock:
                left[k] -= 1
                if left[k] == 0:
                    os.remove(os.path.join(shm, f"{k:05d}.npz"))
                    del left[k]
                    window.release()
        all_done.set()

    threading.Thread(target=drain, daemon=True).start()

    def jobs():
        for k in chunks:
            window.acquire()
            yield cfg, k, shm, widths

    n_feat = max(1, L.get("workers", 8) - len(fits))
    t0 = time.time()
    with ctx.Pool(n_feat) as pool:
        for i, (k, path) in enumerate(pool.imap(_feat_task, jobs())):
            with lock:
                left[k] = len(fits)
            for q in qs.values():
                q.put((k, path))
            if (i + 1) % 50 == 0:
                print(
                    f"pass 2: {i + 1}/{len(chunks)} chunks featurised, "
                    f"{time.time() - t0:.0f} s",
                    flush=True,
                )
    for q in qs.values():
        q.put(None)
    while not all_done.wait(30):
        if any(p.exitcode not in (None, 0) for p in procs):
            raise SystemExit("pass 2: a fitter failed")
    for p in procs:
        p.join()
    shutil.rmtree(shm, ignore_errors=True)
    return finals


# --- main ----------------------------------------------------------------


def valid_features(cfg, rows, path):
    arrays = {"y": np.array([r["label"] for r in rows], np.int8)}
    for b, X in features(cfg, [r["text"] for r in rows]).items():
        arrays[f"indptr_{b}"] = X.indptr.astype(np.int64)
        arrays[f"indices_{b}"] = X.indices
    np.savez(path, **arrays)
    return arrays


def main_fit(cfg):
    from .dataset import real_mix
    from .evaluate import read_valid
    from .standalone import valid_rows

    L = cfg["linear"]
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    bits_list = sorted(L["bits"])
    lo, hi, mc = L["ngram_min"], L["ngram_max"], L["max_chars"]
    times = {}
    t0 = time.time()
    plan = make_plan(cfg)
    n_pos = plan["rows_clean"]
    shares, mix = real_mix(
        data_dir(cfg, "positives"), cfg["train"].get("real") or {}, n_pos, 2
    )
    st = cfg["train"].get("standalone") or {}
    sa = None
    if st.get("share"):
        sa = {"path": resolve(st["tokens"]), "p": st["share"]}
    print(
        "plan:",
        json.dumps(
            {k: v for k, v in plan.items() if k not in ("order", "shards")}
        ),
        flush=True,
    )
    print("positives:", json.dumps(shares), flush=True)

    # resume caches, each keyed on the settings its contents depend on
    ckey = chunk_key(cfg, plan, mix, sa)
    L = {**L, "chunk_dir": os.path.join(resolve(L["chunk_dir"]), ckey)}
    cfg = {**cfg, "linear": L}
    sgd = L.get("sgd", {})
    nb_alpha = float(L.get("nb_alpha", 1.0))
    fit_parts = {
        "chunks": ckey,
        "enc": [lo, hi, mc],
        "nb_alpha": nb_alpha,
        "loss": sgd.get("loss", "log_loss"),
        "average": sgd.get("average", True),
    }

    def cached_dir(name, **parts):
        d = os.path.join(work, f"{name}_{cache_key(**parts)}")
        os.makedirs(d, exist_ok=True)
        return d

    counts_dir = cached_dir(
        "pass1", chunks=ckey, enc=[lo, hi, mc], bits=bits_list
    )
    counts_path = os.path.join(counts_dir, "counts.npz")
    drawn_path = os.path.join(counts_dir, "drawn.json")
    if os.path.exists(drawn_path):  # written last
        with np.load(counts_path) as z:
            counts = {b: z[str(b)] for b in bits_list}
        with open(drawn_path) as f:
            drawn = json.load(f)
    else:
        counts, tags, langs, redrawn = pass1(cfg, plan, mix, sa, counts_dir)
        np.savez(counts_path, **{str(b): v for b, v in counts.items()})
        drawn = {
            "tags": dict(tags),
            "langs": dict(langs),
            "benchmark_redrawn": dict(redrawn),
        }
        with open(drawn_path, "w") as f:
            json.dump(drawn, f)
    times["pass1_s"] = round(time.time() - t0)
    n_rows = sum(drawn["tags"].values())
    print(f"pass 1 done: {n_rows} rows, {times['pass1_s']} s", flush=True)
    ratio_paths = {}
    for b in bits_list:
        p = os.path.join(work, f"ratio_{b}.npy")
        np.save(p, nb_ratio_counts(counts[b], nb_alpha))
        ratio_paths[b] = p

    # validation rows equal to a benchmark text (generated or augmented
    # rows of the shared set) never reach selection or calibration
    from .build_data import key

    excl = excluded_keys(cfg)
    all_rows = read_valid(cfg)
    rows = [r for r in all_rows if key(r["text"]) not in excl]
    valid_dropped = len(all_rows) - len(rows)
    print(
        f"validation: {valid_dropped} rows equal a benchmark text, left out"
        " of selection and calibration",
        flush=True,
    )
    valid_path = os.path.join(work, "valid.npz")
    v = valid_features(cfg, rows, valid_path)
    vy = v["y"]

    # pilot: c of alpha = c / rows on the first chunks
    t1 = time.time()
    pb = sgd.get("pilot_bits", bits_list[-1])
    P = min(sgd.get("pilot_chunks", 30), plan["chunks"])
    pilot_c = sgd.get("pilot_c", [1.0])
    pilot_dir = cached_dir(
        "pilot", **fit_parts, bits=pb, pilot_chunks=P, pilot_c=pilot_c
    )
    pilot_path = os.path.join(pilot_dir, "pilot.json")
    if os.path.exists(pilot_path):
        with open(pilot_path) as f:
            pilot = json.load(f)
    else:
        n_p = n_rows * P / plan["chunks"]
        fits = {f"pilot_c{c}": (pb, c / n_p) for c in pilot_c}
        res = run_sgd(
            cfg, plan["order"][:P], fits, ratio_paths, valid_path, pilot_dir
        )
        pilot = {"chunks": P, "rows": round(n_p), "bits": pb, "fits": {}}
        for c in pilot_c:
            r = res[f"pilot_c{c}"]
            pilot["fits"][str(c)] = {
                k: r[k] for k in ("precision", "recall", "f1", "fpr")
            }
        with open(pilot_path, "w") as f:
            json.dump(pilot, f, indent=1)
    c_best = float(max(pilot["fits"], key=lambda c: pilot["fits"][c]["f1"]))
    times["pilot_s"] = round(time.time() - t1)

    t2 = time.time()
    order = []
    for e in range(sgd.get("epochs", 1)):
        o = list(plan["order"])
        if e:
            random.Random(f"{cfg['seed']}:v3:epoch:{e}").shuffle(o)
        order += o
    if sgd.get("max_chunks"):  # a uniform subset: the order is shuffled
        order = order[: sgd["max_chunks"]]
    n_fit = n_rows * min(len(order), plan["chunks"]) / plan["chunks"]
    alpha = c_best / n_fit
    print(
        f"pilot: {json.dumps(pilot['fits'])}; c {c_best}, alpha {alpha:.3g}"
        f" over {len(order)} chunks",
        flush=True,
    )
    # linear.fit_bits (default linear.bits): the widths fitted in this run;
    # widths fitted by an earlier run are reused (fit 22 first, then sweep)
    fit_bits = sorted(L.get("fit_bits") or bits_list)
    fit_dir = cached_dir(
        "fits",
        **fit_parts,
        alpha=alpha,
        epochs=sgd.get("epochs", 1),
        chunks_fitted=len(order),
    )
    finals_path = os.path.join(fit_dir, "finals.json")
    finals = {}
    if os.path.exists(finals_path):
        with open(finals_path) as f:
            finals = json.load(f)
    fits = {
        f"bits{b}": (b, alpha)
        for b in fit_bits
        if f"bits{b}" not in finals
        or not os.path.exists(os.path.join(fit_dir, f"sgd_bits{b}.npz"))
    }
    if fits:
        finals.update(
            run_sgd(cfg, order, fits, ratio_paths, valid_path, fit_dir)
        )
        with open(finals_path, "w") as f:
            json.dump(finals, f, indent=1)
    bits_list = sorted(
        b
        for b in bits_list
        if os.path.exists(os.path.join(fit_dir, f"sgd_bits{b}.npz"))
    )
    times["sgd_s"] = round(time.time() - t2)

    grid, models = [], {}
    for b in bits_list:
        with np.load(os.path.join(fit_dir, f"sgd_bits{b}.npz")) as z:
            coef, b0 = z["coef"], float(z["intercept"])
        w = coef.astype(np.float64) * np.load(ratio_paths[b]).astype(
            np.float64
        )
        Xv = _design(v[f"indptr_{b}"], v[f"indices_{b}"], np.ones(1 << b))
        m = f1(vy, Xv @ w + b0)
        rec = {
            "method": "nbsvm-sgd",
            "bits": b,
            "alpha": alpha,
            "chunks": finals[f"bits{b}"]["chunks"],
            "seconds": finals[f"bits{b}"]["seconds"],
            **m,
        }
        print("fitted", json.dumps(rec), flush=True)
        grid.append(rec)
        models[b] = (w, b0, Xv)
    best = max(g["f1"] for g in grid)
    tol = float(L.get("f1_tolerance", 0.003))
    bits = min(g["bits"] for g in grid if g["f1"] >= best - tol)
    w, b0, Xv = models[bits]
    print(f"shipping nbsvm-sgd at bits {bits}", flush=True)

    z = Xv @ w + b0
    pa, pb_ = platt(z, vy)
    w_cal, b_cal = w * pa, b0 * pa + pb_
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
        "best_f1": {"nbsvm-sgd": best},
    }
    print("int8:", json.dumps({**qrec, "agree": agree}), flush=True)
    sa_rows = None
    if sa:
        src = L.get("standalone_valid")
        if src and os.path.exists(resolve(src)):
            with open(resolve(src), encoding="utf-8") as f:
                sa_rows = [json.loads(line) for line in f]
        else:
            sa_rows = valid_rows(sa["path"], 1000, cfg["seed"])
        with open(os.path.join(out, "valid_standalone.jsonl"), "w") as f:
            for r in sa_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        Xs = bucket_matrix([r["text"] for r in sa_rows], bits, lo, hi, mc)
        Xs = _design(Xs.indptr, Xs.indices, np.ones(1 << bits))
        zs_f = Xs @ w_cal + b_cal
        zs_q = Xs @ q.astype(np.float64) * s + b_cal
        metrics["standalone_valid"] = {
            "rows": len(sa_rows),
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
            "method": "nbsvm-sgd",
            "alpha": alpha,
            "pilot_c": c_best,
            "rows": n_rows,
            "positives": n_rows // 2,
            "chunks": plan["chunks"],
            "corpus_rows": plan["rows_corpus"],
            "seed": cfg["seed"],
            "platt": {"a": pa, "b": pb_},
            "quantisation": qrec,
            "nonzero_weights": int(np.count_nonzero(q)),
            "positives_seen": shares,
            "benchmark_redrawn": drawn["benchmark_redrawn"],
            "benchmark_filter": "linear_v3.build_chunk / _redraw: drawn "
            "rows equal to a benchmark text (build_data.key) are redrawn",
            "validation_rows_left_out": valid_dropped,
            "chunks_fitted": len(order),
        },
        "metrics": metrics,
    }
    with open(os.path.join(out, BIN), "wb") as f:
        f.write(data)
    write_meta(out, meta)
    scorer = Scorer(out)
    k = min(len(rows), int(L.get("check_rows", 2000)))
    ref = np.array([scorer.score(r["text"]) for r in rows[:k]])
    p_np = 1 / (1 + np.exp(-z_int8[:k]))
    p_np[np.diff(v[f"indptr_{bits}"][: k + 1]) == 0] = 0.0
    metrics["reference_check"] = {
        "rows": k,
        "max_abs_diff": float(np.max(np.abs(ref - p_np))),
        "decisions_equal": float(np.mean((ref >= 0.5) == (p_np >= 0.5))),
    }
    write_meta(out, meta)
    shares["drawn"] = {
        t: n
        for t, n in drawn["tags"].items()
        if t.startswith(("real:", "standalone"))
    }
    with open(os.path.join(out, "shares.json"), "w") as f:
        json.dump(shares, f, indent=1)
    times["total_s"] = round(time.time() - t0)
    with open(os.path.join(out, "fit.json"), "w") as f:
        json.dump(
            {
                "plan": {k: v for k, v in plan.items() if k != "order"},
                "times": times,
                "pilot": pilot,
                "grid": grid,
                "finals": finals,
                "drawn": drawn,
                "rows_by_language": drawn["langs"],
            },
            f,
            indent=1,
            ensure_ascii=False,
        )
    print("reference check:", json.dumps(metrics["reference_check"]))
    print(
        "validation float",
        json.dumps(metrics["validation_float"]),
        "int8",
        json.dumps(metrics["validation_int8"]),
        flush=True,
    )
    print("times", json.dumps(times), flush=True)
    if agree < float(L.get("min_agree", 0.995)):
        raise SystemExit(f"int8 gate: agreement {agree:.4%} below the gate")
    if metrics["reference_check"]["max_abs_diff"] > 1e-6:
        raise SystemExit("the pure-Python scorer disagrees with numpy")


# --- comparison ----------------------------------------------------------


def _score_job(job):
    model_dir, texts = job
    s = Scorer(model_dir)
    return [s.score(t) for t in texts]


def score_all(model_dir, texts, workers):
    step = max(1, -(-len(texts) // (workers * 4)))
    jobs = [
        (model_dir, texts[a : a + step]) for a in range(0, len(texts), step)
    ]
    with mp.get_context("fork").Pool(workers) as pool:
        return [x for part in pool.map(_score_job, jobs) for x in part]


def compare(cfg):
    from .evaluate import f1_report, read_valid

    root = resolve(cfg["corpus"]["dir"])
    workers = cfg["linear"].get("heldout_workers", 8)
    models = {
        "v1": resolve("runs/linear"),
        "v2": resolve("runs/linear_v2"),
        "v3": run_dir(cfg),
    }
    valid = read_valid(cfg)
    with open(run_dir(cfg, "valid_standalone.jsonl"), encoding="utf-8") as f:
        slice_ = [json.loads(line) for line in f]
    ev = {}
    for name in ("indist", "heldout"):
        with open(
            os.path.join(root, "eval", f"{name}.jsonl"), encoding="utf-8"
        ) as f:
            ev[name] = [json.loads(line) for line in f]
    out = {
        "validation": {},
        "hardneg_fpr": {},
        "short_token_slice": {},
        "by_language": {},
        "expectations": {},
    }
    langs = sorted({r["lang"] for rows in ev.values() for r in rows})
    for m, d in models.items():
        s_val = np.array(score_all(d, [r["text"] for r in valid], workers))
        y = np.array([r["label"] for r in valid])
        out["validation"][m] = f1_report(y, (s_val >= 0.5).astype(int))
        hn = np.array(
            [r["label"] == 0 and r["role"] == "hardneg" for r in valid]
        )
        out["hardneg_fpr"][m] = float(np.mean(s_val[hn] >= 0.5))
        s_sl = np.array(score_all(d, [r["text"] for r in slice_], workers))
        out["short_token_slice"][m] = float(np.mean(s_sl >= 0.5))
        for name, rows in ev.items():
            sc = np.array(score_all(d, [r["text"] for r in rows], workers))
            lang = np.array([r["lang"] for r in rows])
            for g in langs:
                sel = lang == g
                rec = (
                    out["by_language"]
                    .setdefault(g, {})
                    .setdefault(name, {"rows": int(sel.sum())})
                )
                rec[m] = float(np.mean(sc[sel] >= 0.5)) if sel.any() else None
                if name == "heldout" and sel.any():
                    rec["source"] = sorted(
                        {r["source"] for r, k in zip(rows, sel) if k}
                    )
        rep = os.path.join(d, "report.json")
        if os.path.exists(rep):
            with open(rep) as f:
                x = json.load(f)["expectations"]
            out["expectations"][m] = {"passed": x["passed"], "rows": x["rows"]}
        print(f"compare: {m} scored", flush=True)
    gaps = []
    for g in CORE_LANGS:
        r = out["by_language"].get(g)
        if r and "heldout" in r and "indist" in r:
            gaps.append((r["heldout"]["v3"] - r["indist"]["v3"], g))
    out["worst_heldout_gap_v3"] = [g for _d, g in sorted(gaps, reverse=True)]
    out["notes"] = [
        "v1 and v2 as released were fitted without a benchmark redraw "
        "filter (linear.py has one since); v3 drew no row equal to a "
        "benchmark text",
        "validation: the original 20,000 rows for all three; v3 left the "
        "rows equal to a benchmark text out of its selection and Platt fit",
        "held-out genre: Leipzig news per core language (th: Wikipedia), "
        "never in v3's training; v1 and v2 never saw the corpus at all",
    ]
    with open(run_dir(cfg, "compare.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "validation",
                    "hardneg_fpr",
                    "short_token_slice",
                    "expectations",
                )
            }
        )
    )
    print(
        f"{'lang':<6}"
        + "".join(f"{n + ' ' + m:>11}" for n in ("in", "out") for m in models)
    )
    for g in langs:
        r = out["by_language"][g]
        cells = ""
        for n in ("indist", "heldout"):
            for m in models:
                x = r.get(n, {}).get(m)
                cells += f"{x:>11.4f}" if x is not None else f"{'-':>11}"
        print(f"{g:<6}{cells}")


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.linear_v3")
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="key=value")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.compare:
        compare(cfg)
    else:
        main_fit(cfg)


if __name__ == "__main__":
    main()
