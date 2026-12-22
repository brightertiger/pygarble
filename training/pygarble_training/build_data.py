"""Build the clean-row stores, the real-positive stores, the held-out real
checks and the fixed validation set from a config.

  python -m pygarble_training.build_data CONFIG --exclude-texts FILE...

1. Each clean source of `data.sources` is streamed until its cap (an int:
   rows of any role; a mapping: rows per role, and `per_lang` rows per
   language) or until `data.source_limit_s` seconds have passed (then the
   rows so far are kept and the source is marked `timed_out`). Rows are
   deduplicated within the source; a row whose normalised text (NFKC,
   casefold, whitespace collapsed) equals a benchmark text of
   --exclude-texts is dropped and counted. DATA/sources/<id>.jsonl and
   <id>.json; a finished source is not streamed again on rerun.
2. The real sources of `data.real` (real_sources.py) run in the same pool
   under the same limit and benchmark filter: DATA/real/<id>.jsonl. The
   ones that need a vocabulary (PAN-WVC, DGA) start once the vocabulary
   sources (`data.vocab_sources`) are done; the vocabulary is every 3+
   letter word seen twice in their clean rows (en, de, es). Sources with
   use "holdout" are written to DATA/realcheck/<id>.jsonl and never enter
   training: their texts join the exclusion filter of every training row.
3. Merge: a source with more than 5 distinctive benchmark matches (the
   normalised text has at least data.match_min_chars characters and
   data.match_min_words words; 0 and 0 count every match) is dropped whole;
   rows matching a held-out real text are dropped and counted; rows are
   deduplicated across sources; a hash-chosen share is held out (at least
   data.holdout_min_per_lang rows per role and language). Clean rows of the
   real training sources join the clean rows (role from data.real), their
   positives go to DATA/positives (training) and DATA/positives_valid
   (data.real_valid_share held out). DATA/store and DATA/store_valid hold
   the clean rows.
4. DATA/valid.jsonl: half held-out clean rows (at least
   data.valid_min_per_lang per core language and romanised group, some
   augmented), half
   positives: up to data.valid_real_rows held-out real positives, the rest
   generated from the held-out clean rows, fixed seed.
5. DATA/manifest.json, then DATA/DONE.

--exclude-texts files: .csv/.xls/.tsv (columns named text, response,
sentence or content; else the first column; UTF-8, else cp1252), .jsonl
(field text) or plain text (one row per line).
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import os
import pickle
import queue
import random
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor, wait

from . import (
    CORE_LANGS,
    base_lang,
    data_dir,
    dataset,
    is_reported,
    load_config,
    resolve,
)
from .real_sources import REAL_SOURCES, real_rows
from .sources import SOURCES, rows

MAX_MATCHES = 5
TEXT_COLUMNS = ("text", "response", "sentence", "content")
WORD3 = re.compile(r"[^\W\d_]{3,}")
VOCAB_LANGS = ("en", "de", "es")
NEEDS_VOCAB = ("pan_wvc10", "pan_wvc11", "dga")


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def match_size(text):
    """(characters, words) of a normalised text: the size of a match."""
    t = norm(text)
    return len(t), len(t.split())


def key(text):
    h = hashlib.blake2b(norm(text).encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def read_texts(path):
    raw = open(path, "rb").read()
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        s = raw.decode("cp1252", errors="replace")
    low = path.lower()
    if low.endswith((".csv", ".xls", ".tsv")):
        reader = csv.reader(
            io.StringIO(s, newline=""),
            delimiter="\t" if low.endswith(".tsv") else ",",
        )
        header = next(reader, [])
        cols = [
            i
            for i, h in enumerate(header)
            if h.strip().lower() in TEXT_COLUMNS
        ] or [0]
        for row in reader:
            for i in cols:
                if i < len(row):
                    yield row[i]
    elif low.endswith(".jsonl"):
        for line in s.splitlines():
            if line.strip():
                yield json.loads(line).get("text", "")
    else:
        yield from s.splitlines()


def exclusion_keys(paths):
    keys = set()
    for p in paths:
        for t in read_texts(p):
            if t.strip():
                keys.add(key(t))
    return keys


def parse_cap(cap):
    """-> (total or None, {role: cap} or None, per_lang or None)."""
    if isinstance(cap, int):
        return cap, None, None
    cap = dict(cap)
    per_lang = cap.pop("per_lang", None)
    total = cap.pop("total", None)
    return total, cap or None, per_lang


def scale_cap(cap, scale, floor=20):
    """A cap times data.cap_scale (smoke runs), at least `floor`."""
    if scale == 1:
        return cap
    if isinstance(cap, int):
        return max(floor, int(cap * scale))
    return {k: max(floor // 4, int(v * scale)) for k, v in cap.items()}


class TimeUp(Exception):
    pass


def timed(make_iter, deadline):
    """Items of make_iter() read in a daemon thread, until the deadline:
    a source stalled in a network read cannot hold the caller."""
    q, stop, end = queue.Queue(maxsize=4096), threading.Event(), object()

    def run():
        try:
            for x in make_iter():
                while not stop.is_set():
                    try:
                        q.put(x, timeout=1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
            q.put(end)
        except BaseException as e:  # handed to the consumer
            q.put(e)

    threading.Thread(target=run, daemon=True).start()
    try:
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise TimeUp()
            try:
                x = q.get(timeout=left)
            except queue.Empty:
                raise TimeUp()
            if x is end:
                return
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        stop.set()


def with_retries(sid, deadline, fn, attempts=5):
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:  # network trouble: start the source again
            wait_s = min(30 * (attempt + 1), max(0, deadline - time.time()))
            print(
                f"[{sid}] attempt {attempt + 1} failed: {e!r}; retry in "
                f"{wait_s:.0f}s",
                flush=True,
            )
            if time.time() + wait_s >= deadline:
                break
            time.sleep(wait_s)
    raise RuntimeError(f"source {sid} failed")


def _excluded(excl_path):
    with open(excl_path, encoding="utf-8") as f:
        return set(json.load(f))


def build_source(sid, cap, out_dir, raw_dir, seed, excl_path, limit):
    if os.path.exists(os.path.join(out_dir, f"{sid}.json")):
        return sid, "cached"
    excluded = _excluded(excl_path)
    deadline = time.time() + limit
    total, by_role, per_lang = parse_cap(cap)
    return sid, with_retries(
        sid,
        deadline,
        lambda: _build_source(
            SOURCES[sid],
            total,
            by_role,
            per_lang,
            out_dir,
            raw_dir,
            seed,
            excluded,
            deadline,
        ),
    )


def _build_source(
    src, total, by_role, per_lang, out_dir, raw_dir, seed, excluded, deadline
):
    seen, matches, read, timed_out = set(), [], 0, False
    roles, langs = collections.Counter(), collections.Counter()
    t0 = time.time()
    tmp = os.path.join(out_dir, f"{src.id}.jsonl.part")
    with open(tmp, "w", encoding="utf-8") as f:
        try:
            for text, role, lang in timed(
                lambda: rows(src, raw_dir, seed), deadline
            ):
                read += 1
                if by_role is not None and roles[role] >= by_role.get(role, 0):
                    if all(roles[r] >= c for r, c in by_role.items()):
                        break
                    continue
                lang = base_lang(lang)
                if per_lang is not None and langs[lang] >= per_lang:
                    continue
                k = key(text)
                if k in seen:
                    continue
                seen.add(k)
                if k in excluded:
                    matches.append(match_size(text))
                    continue
                rec = {"t": text, "r": role, "l": lang}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                roles[role] += 1
                langs[lang] += 1
                n = sum(roles.values())
                if n % 100000 == 0:
                    print(
                        f"[{src.id}] {n} rows ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                if total is not None and n >= total:
                    break
        except TimeUp:
            timed_out = True
            print(f"[{src.id}] time limit: keeping {read} rows", flush=True)
    os.replace(tmp, os.path.join(out_dir, f"{src.id}.jsonl"))
    stats = {
        "id": src.id,
        "kind": "clean",
        "repo": src.repo,
        "config": src.config,
        "url": src.url,
        "licence": src.licence,
        "note": src.note,
        "read": read,
        "rows": sum(roles.values()),
        "roles": dict(roles),
        "languages": dict(langs.most_common()),
        "benchmark_matches": len(matches),
        "match_sizes": matches,
        "timed_out": timed_out,
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(out_dir, f"{src.id}.json"), "w") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(
        f"[{src.id}] done: {stats['rows']} rows, {len(matches)} benchmark "
        f"matches, {stats['seconds']}s{' (timed out)' if timed_out else ''}",
        flush=True,
    )
    return "built"


def build_real(sid, opts, out_dir, raw_dir, seed, excl_path, vocab_path, lim):
    """One real source: DATA/real/<id>.jsonl rows {t, y, l, k}."""
    if os.path.exists(os.path.join(out_dir, f"{sid}.json")):
        return sid, "cached"
    excluded = _excluded(excl_path)
    vocab = None
    if vocab_path and os.path.exists(vocab_path):
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
    deadline = time.time() + lim
    src = REAL_SOURCES[sid]

    def run():
        t0, seen, matches, timed_out = time.time(), set(), [], False
        counts = collections.Counter()
        tmp = os.path.join(out_dir, f"{sid}.jsonl.part")
        with open(tmp, "w", encoding="utf-8") as f:
            try:
                for r in timed(
                    lambda: real_rows(
                        sid, raw_dir, vocab, seed, opts.get("max_rows")
                    ),
                    deadline,
                ):
                    k = key(r["text"])
                    if k in seen:
                        continue
                    seen.add(k)
                    if k in excluded:
                        matches.append(match_size(r["text"]))
                        continue
                    rec = {
                        "t": r["text"],
                        "y": r["label"],
                        "l": base_lang(r["lang"]),
                        "k": r["kind"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counts[(r["label"], rec["l"])] += 1
            except TimeUp:
                timed_out = True
        os.replace(tmp, os.path.join(out_dir, f"{sid}.jsonl"))
        lab = collections.Counter()
        for (y, _l), n in counts.items():
            lab[{0: "clean", 1: "positive"}.get(y, "unlabelled")] += n
        stats = {
            "id": sid,
            "kind": "real",
            "use": src.use,
            "url": src.url,
            "licence": src.licence,
            "note": src.note,
            "rows": sum(counts.values()),
            "labels": dict(lab),
            "languages": sorted({lang for _y, lang in counts}),
            "source_stats": src.extra.get("stats"),
            "benchmark_matches": len(matches),
            "match_sizes": matches,
            "timed_out": timed_out,
            "seconds": round(time.time() - t0),
        }
        with open(os.path.join(out_dir, f"{sid}.json"), "w") as f:
            json.dump(stats, f, indent=1, ensure_ascii=False, default=str)
        print(f"[{sid}] done: {json.dumps(lab)}", flush=True)
        return "built"

    return sid, with_retries(sid, deadline, run)


def build_vocab(src_dir, sids, path, max_rows=300000):
    """Words (3+ letters, seen twice) of the clean rows in en, de, es."""
    counts = {lang: collections.Counter() for lang in VOCAB_LANGS}
    used = collections.Counter()
    for sid in sids:
        p = os.path.join(src_dir, f"{sid}.jsonl")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["l"] in counts and used[r["l"]] < max_rows:
                    used[r["l"]] += 1
                    counts[r["l"]].update(
                        w.lower() for w in WORD3.findall(r["t"])
                    )
    vocab = {
        lang: {w for w, n in c.items() if n >= 2} for lang, c in counts.items()
    }
    with open(path + ".part", "wb") as f:
        pickle.dump(vocab, f)
    os.replace(path + ".part", path)
    sizes = {lang: len(v) for lang, v in vocab.items()}
    print(f"vocabulary from {dict(used)} rows: {sizes}", flush=True)
    return {"rows": dict(used), "words": sizes}


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_realcheck(real_dir, out, sids):
    """Held-out real sources -> DATA/realcheck/<id>.jsonl; -> their keys."""
    os.makedirs(out, exist_ok=True)
    keys = set()
    for sid in sids:
        n = 0
        with open(os.path.join(out, f"{sid}.jsonl"), "w") as f:
            for r in _jsonl(os.path.join(real_dir, f"{sid}.jsonl")):
                keys.add(key(r["t"]))
                rec = {"text": r["t"], "label": r["y"], "lang": r["l"]}
                rec["kind"] = r["k"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        print(f"[{sid}] held out: {n} rows in realcheck/", flush=True)
    return keys


def merge(cfg, out, src_dir, real_dir, holdout_keys):
    """Deduplicate across sources, hold out rows, write the stores."""
    d = cfg["data"]
    real_cfg = d.get("real") or {}
    train_real = [s for s in real_cfg if REAL_SOURCES[s].use == "train"]
    stats, merged_path = {}, os.path.join(out, "merged.jsonl")
    seen, by_lang = set(), collections.Counter()
    pos_train, pos_valid = [], []
    real_share = d.get("real_valid_share", 0.1)

    def take(s, r, k):
        if k in holdout_keys:
            s["holdout_matches"] += 1
            return False
        if k in seen:
            return False
        seen.add(k)
        return True

    with open(merged_path + ".part", "w", encoding="utf-8") as m:
        for sid in list(d["sources"]) + train_real:
            real = sid in train_real
            sdir = real_dir if real else src_dir
            with open(os.path.join(sdir, f"{sid}.json")) as f:
                s = json.load(f)
            s["distinctive_matches"] = sum(
                c >= d.get("match_min_chars", 25)
                and w >= d.get("match_min_words", 4)
                for c, w in s.pop("match_sizes", [])
            )
            s["dropped"] = s["distinctive_matches"] > MAX_MATCHES
            s["kept"], s["holdout_matches"], s["positives_kept"] = 0, 0, 0
            stats[sid] = s
            if s["dropped"]:
                print(
                    f"[{sid}] dropped: {s['distinctive_matches']} "
                    "distinctive benchmark matches",
                    flush=True,
                )
                continue
            role = (real_cfg.get(sid) or {}).get("role", "prose")
            for r in _jsonl(os.path.join(sdir, f"{sid}.jsonl")):
                k = key(r["t"])
                if real and r["y"] == 1:
                    if not take(s, r, k):
                        continue
                    row = {"text": r["t"], "role": "real", "lang": r["l"]}
                    row["source"] = sid
                    held = (k >> 12) % 1000 < real_share * 1000
                    (pos_valid if held else pos_train).append(row)
                    s["positives_kept"] += 1
                    continue
                if real and r["y"] != 0:
                    continue
                if not take(s, r, k):
                    continue
                rec = {"t": r["t"], "r": role if real else r["r"]}
                rec.update(l=r["l"], s=sid, k=k)
                m.write(json.dumps(rec, ensure_ascii=False) + "\n")
                s["kept"] += 1
                by_lang[(rec["r"], rec["l"])] += 1
    os.replace(merged_path + ".part", merged_path)
    total = sum(by_lang.values())
    frac = min(0.5, d["holdout_rows"] / max(total, 1))
    min_lang = d.get("holdout_min_per_lang", 0)
    lang_frac = {
        k: min(0.5, max(frac, min_lang / n)) for k, n in by_lang.items()
    }

    def held(r):
        f = lang_frac[(r["r"], r["l"])]
        return (r["k"] >> 12) % 1000000 < f * 1000000

    def read(want):
        for r in _jsonl(merged_path):
            if held(r) == want:
                yield {
                    "text": r["t"],
                    "role": r["r"],
                    "lang": r["l"],
                    "source": r["s"],
                }

    n_train = dataset.write_store(os.path.join(out, "store"), read(False))
    n_valid = dataset.write_store(os.path.join(out, "store_valid"), read(True))
    dataset.write_store(os.path.join(out, "positives"), pos_train)
    dataset.write_store(os.path.join(out, "positives_valid"), pos_valid)
    os.remove(merged_path)
    pos = {"train": len(pos_train), "holdout": len(pos_valid)}
    return stats, by_lang, n_train, n_valid, pos


def build_valid(cfg, out):
    d, t = cfg["data"], cfg["train"]
    store = dataset.Store(os.path.join(out, "store_valid"))
    rng = random.Random(f"{cfg['seed']}:valid")
    n_clean = d["valid_rows"] // 2
    by_lang = store.lang_index()
    quota = d.get("valid_min_per_lang", 0)
    chosen = []
    for lang in sorted(by_lang):
        if is_reported(lang):
            idx = by_lang[lang].tolist()
            chosen += rng.sample(idx, min(len(idx), quota))
    chosen = chosen[:n_clean]
    taken = set(chosen)
    rest = [i for i in range(len(store)) if i not in taken]
    chosen += rng.sample(rest, min(len(rest), n_clean - len(chosen)))
    out_rows = []
    ex = dataset.Exclusion.load(os.path.join(out, "exclude_keys.json"))
    for i in chosen:
        r = store.row(i)
        r["tag"] = "none"
        if rng.random() < t["p_augment"]:
            text = r["text"]
            got = ex.draw(
                lambda: dataset.generators.augment(rng, text), "augmented"
            )
            if got is not None:  # else the row stays unaugmented
                r["text"], r["tag"] = got
        r["label"] = 0
        out_rows.append(r)
    n_gib = d["valid_rows"] - len(chosen)
    pos = dataset.Store(os.path.join(out, "positives_valid"))
    real = rng.sample(
        range(len(pos)), min(len(pos), d.get("valid_real_rows", 0), n_gib)
    )
    for i in real:
        r = pos.row(i)
        r.update(label=1, role="real", tag="real:" + r["source"])
        out_rows.append(r)
    ctx = dataset.store_context(store, rng)
    for _ in range(n_gib - len(real)):
        text, gen, lang = ex.draw(
            lambda: dataset.gibberish(rng, ctx), "generated", required=True
        )
        out_rows.append(
            {
                "text": text,
                "label": 1,
                "role": "gibberish",
                "lang": base_lang(lang),
                "source": "generated",
                "tag": gen,
            }
        )
    rng.shuffle(out_rows)
    with open(os.path.join(out, "valid.jsonl"), "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    langs = collections.Counter(r["lang"] for r in out_rows if not r["label"])
    return {
        "rows": len(out_rows),
        "clean": len(chosen),
        "positives_real": len(real),
        "positives_generated": n_gib - len(real),
        "benchmark_redraws": ex.redrawn,
        "clean_by_language": dict(langs.most_common()),
    }


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.build_data")
    ap.add_argument("config")
    ap.add_argument(
        "--exclude-texts",
        nargs="+",
        required=True,
        metavar="FILE",
        help="benchmark files; their rows never enter training",
    )
    a = ap.parse_args()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    cfg = load_config(a.config)
    d = cfg["data"]
    out = data_dir(cfg)
    if os.path.exists(os.path.join(out, "DONE")):
        print(f"{out}: already built")
        return
    t_start = time.time()
    src_dir, raw_dir = os.path.join(out, "sources"), os.path.join(out, "raw")
    real_dir = os.path.join(out, "real")
    real_raw = resolve(d.get("real_raw_dir", os.path.join(out, "raw_real")))
    for p in (src_dir, real_dir):
        os.makedirs(p, exist_ok=True)
    real_cfg = d.get("real") or {}
    unknown = [s for s in d["sources"] if s not in SOURCES]
    unknown += [s for s in real_cfg if s not in REAL_SOURCES]
    if unknown:
        sys.exit(f"unknown sources: {unknown}")

    excl = exclusion_keys(a.exclude_texts)
    excl_path = os.path.join(out, "exclude_keys.json")
    with open(excl_path, "w") as f:
        json.dump(sorted(excl), f)
    print(
        f"{len(excl)} benchmark texts excluded from "
        f"{len(a.exclude_texts)} files",
        flush=True,
    )
    limit = d.get("source_limit_s", 1200)
    seed = cfg["seed"]
    scale = d.get("cap_scale", 1)
    caps = {s: scale_cap(c, scale) for s, c in d["sources"].items()}
    for sid in real_cfg:
        real_cfg[sid] = dict(real_cfg[sid] or {})
        if d.get("real_max_rows"):
            real_cfg[sid]["max_rows"] = d["real_max_rows"]
    vocab_path = os.path.join(out, "vocab.pkl")
    vocab_srcs = [s for s in d.get("vocab_sources", []) if s in d["sources"]]
    failed = []
    with ProcessPoolExecutor(max_workers=d.get("workers", 4)) as ex:
        clean = {
            sid: ex.submit(
                build_source,
                sid,
                cap,
                src_dir,
                raw_dir,
                seed,
                excl_path,
                limit,
            )
            for sid, cap in caps.items()
        }

        def real_job(sid):
            return ex.submit(
                build_real,
                sid,
                real_cfg[sid],
                real_dir,
                real_raw,
                seed,
                excl_path,
                vocab_path,
                limit,
            )

        real = {s: real_job(s) for s in real_cfg if s not in NEEDS_VOCAB}
        wait([clean[s] for s in vocab_srcs])
        vocab = build_vocab(src_dir, vocab_srcs, vocab_path)
        real.update({s: real_job(s) for s in real_cfg if s in NEEDS_VOCAB})
        for sid, fut in list(clean.items()) + list(real.items()):
            try:
                fut.result()
            except Exception as e:
                failed.append(f"{sid}: {e!r}")
    if failed:
        print("sources failed (left out):", failed, flush=True)
    ok = set()
    for sid in list(d["sources"]) + list(real_cfg):
        sdir = real_dir if sid in real_cfg else src_dir
        if os.path.exists(os.path.join(sdir, f"{sid}.json")):
            ok.add(sid)
    # the texts of a held-out source are excluded from every training row:
    # without them the build would leak, so it stops (a rerun resumes)
    missing = [
        s for s in real_cfg if REAL_SOURCES[s].use == "holdout" and s not in ok
    ]
    if missing:
        sys.exit(f"held-out sources failed, build stopped: {missing}")
    d["sources"] = {s: c for s, c in d["sources"].items() if s in ok}
    d["real"] = {s: c for s, c in real_cfg.items() if s in ok}
    holdouts = [s for s in d["real"] if REAL_SOURCES[s].use == "holdout"]
    hold_keys = write_realcheck(
        real_dir, os.path.join(out, "realcheck"), holdouts
    )

    stats, by_lang, n_train, n_valid, pos = merge(
        cfg, out, src_dir, real_dir, hold_keys
    )
    for sid in holdouts:
        with open(os.path.join(real_dir, f"{sid}.json")) as f:
            stats[sid] = json.load(f)
        stats[sid].pop("match_sizes", None)
    valid = build_valid(cfg, out)
    roles, langs = collections.Counter(), collections.Counter()
    for (role, lang), n in by_lang.items():
        roles[role] += n
        langs[lang] += n
    total = sum(roles.values())
    core = {lang: round(langs[lang] / max(total, 1), 4) for lang in CORE_LANGS}
    tail = sum(n for lang, n in langs.items() if lang not in CORE_LANGS)
    manifest = {
        "config": os.path.basename(cfg["_path"]),
        "seconds": round(time.time() - t_start),
        "exclusion": {
            "files": [os.path.basename(p) for p in a.exclude_texts],
            "texts": len(excl),
            "max_matches_per_source": MAX_MATCHES,
            "match_min_chars": d.get("match_min_chars", 25),
            "match_min_words": d.get("match_min_words", 4),
            "rows_dropped": sum(
                s.get("benchmark_matches", 0) for s in stats.values()
            ),
            "sources_dropped": [
                k for k, s in stats.items() if s.get("dropped")
            ],
            "holdout_texts": len(hold_keys),
            "holdout_rows_dropped": sum(
                s.get("holdout_matches", 0) for s in stats.values()
            ),
        },
        "failed": failed,
        "sources": list(stats.values()),
        "vocabulary": vocab,
        "rows": {"unique": total, "train": n_train, "holdout": n_valid},
        "real_positives": pos,
        "mix": {r: round(n / max(total, 1), 4) for r, n in roles.items()},
        "language_share": {
            "core": core,
            "tail": round(tail / max(total, 1), 4),
            "languages": len(langs),
        },
        "valid": valid,
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False, default=str)
    open(os.path.join(out, "DONE"), "w").close()
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in ("seconds", "rows", "real_positives", "mix")
            }
        ),
        flush=True,
    )
    print("core language shares", json.dumps(core), flush=True)


if __name__ == "__main__":
    main()
