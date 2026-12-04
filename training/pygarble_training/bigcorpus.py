"""Large clean corpus for the lightweight models (BIGCORPUS-PLAN.md).

  python -m pygarble_training.bigcorpus configs/bigcorpus.yaml

Streams Leipzig Corpora Collection tarballs and Hugging Face Hub parquet
files into OUT/clean/<lang>/<source_id>.txt.gz: one row per line, 1 to
max_chars characters, deduplicated within the source (build_data.key),
benchmark-filtered and held-out-real filtered. A source with more than
max_matches distinctive benchmark matches is dropped whole.

Resumable: a shard is written as .txt.gz.part and renamed when complete,
and a finished source leaves <source_id>.json, so a rerun skips it. Every
source has a time limit; on reaching it the rows so far are kept. When all
sources are done, held-out rows that also occur in a training shard of the
same language are removed, the rows of the stores the transformer data
build wrote are counted per language, and OUT/manifest.json and OUT/DONE
are written.
"""

import collections
import glob
import gzip
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tarfile
import time

import yaml

from .build_data import key, match_size

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

_END = re.compile(r"([.!?…؟۔।॥][\"'”’»)\]]*)\s+")
_CJK = re.compile(r"([。！？!?။។][」』”’\"')）]*)")
_CTRL = {c: " " for c in range(32)}
CJK_SPLIT = {"zh", "ja", "yue", "my", "km"}
CHUNK_SPLIT = {"th", "lo"}  # no sentence mark: chunk at spaces


class TimeUp(Exception):
    pass


class Full(Exception):
    pass


def _chunks(text, size):
    out, cur = [], ""
    for w in text.split(" "):
        while len(w) > size:
            if cur:
                out.append(cur)
                cur = ""
            out.append(w[:size])
            w = w[size:]
        if cur and len(cur) + 1 + len(w) > size:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        out.append(cur)
    return out


def sentences(text, lang, max_chars=1000, split=True, chunk=200):
    """Rows of 1 to max_chars characters, whitespace collapsed, from one
    document (split) or one line that is already a sentence."""
    base = lang.split("-")[0]
    for line in text.splitlines():
        line = " ".join(line.translate(_CTRL).split())
        if not line:
            continue
        if not split:
            parts = [line]
        elif base in CHUNK_SPLIT:
            parts = _chunks(line, chunk)
        elif base in CJK_SPLIT:
            parts = _CJK.sub("\\1\n", line).split("\n")
        else:
            parts = []
            for p in _END.sub("\\1\n", line).split("\n"):
                if parts and p[:1].islower():
                    parts[-1] += " " + p
                else:
                    parts.append(p)
        for p in parts:
            p = p.strip()
            if len(p) > max_chars:
                yield from _chunks(p, max_chars)
            elif p:
                yield p


def _leipzig_file(url, deadline):
    """Sentences of one Leipzig tarball, streamed through curl (which
    aborts a stalled transfer); FileNotFoundError on 404."""
    cmd = ["curl", "-sSfL", "--connect-timeout", "30", "--speed-limit"]
    cmd += ["100000", "--speed-time", "60", url]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tar:
            for m in tar:
                if not m.name.endswith("-sentences.txt"):
                    continue
                for i, line in enumerate(tar.extractfile(m)):
                    if i % 1000 == 0 and time.time() > deadline:
                        raise TimeUp
                    line = line.decode("utf-8", "replace")
                    yield line.split("\t", 1)[-1]
                return
        raise EOFError("no sentences file")
    except tarfile.ReadError:
        if proc.wait() == 22:
            raise FileNotFoundError(url)
        raise
    finally:
        proc.kill()
        proc.wait()


def _leipzig_texts(job, cfg, deadline, stats):
    for name in job["leipzig"]:
        url = cfg["leipzig_url"].format(name=name)
        for attempt in range(3):
            try:
                yield from _leipzig_file(url, deadline)
                stats["files"].append(name)
                break
            except FileNotFoundError:
                break
            except (OSError, EOFError, tarfile.TarError) as e:
                print(f"[{job['key']}] {name}: {e!r} (retry)", flush=True)
                time.sleep(10 * (attempt + 1))
        if name not in stats["files"]:
            stats["missing"].append(name)


def _hub_texts(job, cfg, deadline, stats):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=False)
    col = job.get("column", "text")
    for path in job["files"]:
        full, group, attempt = f"datasets/{job['hub']}/{path}", 0, 0
        while True:
            try:
                with fs.open(full, block_size=32 << 20) as f:
                    p = pq.ParquetFile(f)
                    while group < p.num_row_groups:
                        if time.time() > deadline:
                            raise TimeUp
                        t = p.read_row_group(group, columns=[col])
                        group += 1
                        for text in t.column(0).to_pylist():
                            if text:
                                yield text
                stats["files"].append(path)
                break
            except (OSError, ValueError) as e:
                attempt += 1
                print(f"[{job['key']}] {path}: {e!r}", flush=True)
                if attempt >= 3:
                    stats["missing"].append(path)
                    break
                time.sleep(10 * attempt)


def _keys(cfg):
    with open(cfg["exclude_keys"], encoding="utf-8") as f:
        excluded = set(json.load(f))
    holdout = set()
    for path in sorted(glob.glob(os.path.join(cfg["realcheck_dir"], "*"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                holdout.add(key(json.loads(line)["text"]))
    return excluded, holdout


def run_source(job, cfg):
    """Build one shard; -> its stats (also written to <id>.json)."""
    out_dir = os.path.join(cfg["out"], "clean", job["lang"])
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, job["id"])
    excluded, holdout = _keys(cfg)
    t0 = time.time()
    deadline = t0 + job.get("seconds", cfg["source_seconds"])
    cap = job.get("rows")
    stats = {"files": [], "missing": []}
    seen, matches = set(), []
    read = rows = held = 0
    timed_out = False
    leipzig = "leipzig" in job
    texts = (_leipzig_texts if leipzig else _hub_texts)(
        job, cfg, deadline, stats
    )
    with gzip.open(
        base + ".txt.gz.part", "wt", encoding="utf-8", compresslevel=3
    ) as f:
        try:
            for text in texts:
                for s in sentences(
                    text, job["lang"], cfg["max_chars"], split=not leipzig
                ):
                    read += 1
                    k = key(s)
                    if k in seen:
                        continue
                    seen.add(k)
                    if k in excluded:
                        matches.append(match_size(s))
                        continue
                    if k in holdout:
                        held += 1
                        continue
                    f.write(s + "\n")
                    rows += 1
                    if rows % 500000 == 0:
                        print(
                            f"[{job['key']}] {rows} rows "
                            f"({time.time() - t0:.0f}s)",
                            flush=True,
                        )
                    if cap and rows >= cap:
                        raise Full
        except TimeUp:
            timed_out = True
            print(f"[{job['key']}] time limit: keeping {rows}", flush=True)
        except Full:
            pass
        finally:
            texts.close()
    distinctive = sum(
        c >= cfg["match_min_chars"] and w >= cfg["match_min_words"]
        for c, w in matches
    )
    dropped = distinctive > cfg["max_matches"]
    if dropped:
        os.remove(base + ".txt.gz.part")
        print(f"[{job['key']}] dropped: {distinctive} matches", flush=True)
    else:
        os.replace(base + ".txt.gz.part", base + ".txt.gz")
    src = cfg["licences"][job["family"]]
    rec = {
        "id": job["id"],
        "lang": job["lang"],
        "genre": job["genre"],
        "licence": src["licence"],
        "licence_page": src["page"],
        "url": src["url"],
        "heldout": bool(job.get("heldout")),
        "files": stats["files"],
        "missing": stats["missing"],
        "read": read,
        "rows": 0 if dropped else rows,
        "bytes": 0 if dropped else os.path.getsize(base + ".txt.gz"),
        "benchmark_matches": len(matches),
        "distinctive_matches": distinctive,
        "dropped": dropped,
        "holdout_real_matches": held,
        "timed_out": timed_out,
        "seconds": round(time.time() - t0),
    }
    with open(base + ".json.part", "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    os.replace(base + ".json.part", base + ".json")
    print(f"[{job['key']}] done: {rows} rows, {rec['seconds']}s", flush=True)
    return rec


def jobs_of(cfg):
    """Config -> one job per (language, source)."""
    jobs = []
    for lang, srcs in cfg["languages"].items():
        for s in srcs:
            jobs.append({**s, "lang": lang})
    tail = cfg.get("tail") or {}
    for lang, conf in (tail.get("langs") or {}).items():
        jobs.append(
            {
                "id": "fineweb2",
                "genre": "web",
                "hub": "HuggingFaceFW/fineweb-2",
                "files": [f"data/{conf}/train/000_00000.parquet"],
                "rows": tail["rows"],
                "seconds": tail.get("seconds", cfg["source_seconds"]),
                "lang": lang,
            }
        )
    for j in jobs:
        j["key"] = f"{j['lang']}/{j['id']}"
        j["family"] = "leipzig" if "leipzig" in j else j["hub"]
    keys = [j["key"] for j in jobs]
    dup = [k for k, n in collections.Counter(keys).items() if n > 1]
    if dup:
        raise ValueError(f"duplicate sources: {dup}")
    return jobs


def _weight(job):
    return len(job.get("leipzig", ())) * 1e6 + (job.get("rows") or 5e6)


def _limit(cfg):
    w = cfg["workers"]
    if any(os.path.exists(p) for p in w.get("gate", ())):
        return w["after"]
    return w["before"]


def _run(fn, args, todo, cfg, label):
    """Run fn(*args(item)) in processes, at most _limit(cfg) at a time;
    -> items whose process failed."""
    ctx = mp.get_context("spawn")
    pending, running, failed = list(todo), {}, []
    while pending or running:
        while pending and len(running) < _limit(cfg):
            item = pending.pop(0)
            p = ctx.Process(target=fn, args=args(item))
            p.start()
            running[p] = item
        for p in list(running):
            if not p.is_alive():
                p.join()
                if p.exitcode:
                    print(f"[{label}] failed: {running[p]}", flush=True)
                    failed.append(running[p])
                del running[p]
        time.sleep(1)
    return failed


def _rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


def crossfilter(lang, out, heldout_id):
    """Drop held-out rows that also occur in a training shard of lang."""
    d = os.path.join(out, "clean", lang)
    meta_path = os.path.join(d, heldout_id + ".json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("crossfiltered") or meta["dropped"]:
        return
    shard = os.path.join(d, heldout_id + ".txt.gz")
    keys = {key(r) for r in _rows(shard)}
    overlap = set()
    for path in sorted(glob.glob(os.path.join(d, "*.txt.gz"))):
        if path != shard:
            overlap.update(k for k in map(key, _rows(path)) if k in keys)
    rows = 0
    with gzip.open(shard + ".part", "wt", encoding="utf-8") as f:
        for r in _rows(shard):
            if key(r) not in overlap:
                f.write(r + "\n")
                rows += 1
    os.replace(shard + ".part", shard)
    meta.update(
        rows=rows,
        bytes=os.path.getsize(shard),
        train_overlap_dropped=len(overlap),
        crossfiltered=True,
    )
    with open(meta_path + ".part", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    os.replace(meta_path + ".part", meta_path)
    print(f"[{lang}] held out: {rows} rows, -{len(overlap)}", flush=True)


def wired_counts(stores):
    """Rows per language of the transformer data stores (read only)."""
    import numpy as np

    out = {}
    for name, path in (stores or {}).items():
        if not os.path.exists(os.path.join(path, "lang.npy")):
            continue
        with open(os.path.join(path, "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        langs = np.bincount(np.load(os.path.join(path, "lang.npy")))
        out[name] = {
            "path": path,
            "rows": int(langs.sum()),
            "per_lang": {
                vocab["lang"][i]: int(n) for i, n in enumerate(langs) if n
            },
        }
    return out


def manifest(cfg, jobs, failed, wall):
    out = cfg["out"]
    sources, per_lang, heldout = [], {}, {}
    for j in jobs:
        path = os.path.join(out, "clean", j["lang"], j["id"] + ".json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        sources.append(s)
        p = per_lang.setdefault(s["lang"], {"train_rows": 0})
        if s["heldout"]:
            heldout[s["lang"]] = s["id"]
            p["heldout_rows"] = s["rows"]
        else:
            p["train_rows"] += s["rows"]
    wired = wired_counts(cfg.get("wired_stores"))
    for w in wired.values():
        for lang, n in w["per_lang"].items():
            if lang in per_lang:
                per_lang[lang]["wired_rows"] = (
                    per_lang[lang].get("wired_rows", 0) + n
                )
    floors = cfg["floors"]
    below = {}
    for lang in cfg["core"]:
        n = per_lang.get(lang, {}).get("train_rows", 0)
        need = floors.get(lang, floors["default"])
        h = per_lang.get(lang, {}).get("heldout_rows", 0)
        if n < need or h < floors["heldout"]:
            below[lang] = {"train_rows": n, "heldout_rows": h}
    total = sum(p["train_rows"] for p in per_lang.values())
    keys_ex, keys_ho = _keys(cfg)
    return {
        "sources": sources,
        "per_lang": per_lang,
        "heldout": heldout,
        "wired": {
            "note": "read directly by the models, not copied",
            "stores": wired,
        },
        "exclusion": {
            "exclude_keys": cfg["exclude_keys"],
            "texts": len(keys_ex),
            "holdout_real_dir": cfg["realcheck_dir"],
            "holdout_real_texts": len(keys_ho),
            "match_min_chars": cfg["match_min_chars"],
            "match_min_words": cfg["match_min_words"],
            "max_matches_per_source": cfg["max_matches"],
            "rows_dropped": sum(s["benchmark_matches"] for s in sources),
            "holdout_real_rows_dropped": sum(
                s["holdout_real_matches"] for s in sources
            ),
            "sources_dropped": [
                f"{s['lang']}/{s['id']}" for s in sources if s["dropped"]
            ],
        },
        "core": cfg["core"],
        "floors": floors,
        "below_floor": below,
        "train_rows": total,
        "heldout_rows": sum(
            p.get("heldout_rows", 0) for p in per_lang.values()
        ),
        "failed": failed,
        "wall_seconds": round(wall),
    }


def _du(path):
    return sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, fs in os.walk(path)
        for f in fs
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = cfg["out"]
    os.makedirs(os.path.join(out, "clean"), exist_ok=True)
    if os.path.exists(os.path.join(out, "DONE")):
        print("DONE exists; nothing to do", flush=True)
        return
    t0 = time.time()
    runs_path = os.path.join(out, "runs.json")  # seconds of each run
    runs = []
    if os.path.exists(runs_path):
        with open(runs_path) as f:
            runs = json.load(f)
    jobs = jobs_of(cfg)
    todo = [
        j
        for j in jobs
        if not os.path.exists(
            os.path.join(out, "clean", j["lang"], j["id"] + ".json")
        )
    ]
    todo.sort(key=_weight, reverse=True)
    print(f"{len(todo)} of {len(jobs)} sources to build", flush=True)
    failed = _run(run_source, lambda j: (j, cfg), todo, cfg, "source")
    if failed:  # one more try for sources whose process died
        failed = _run(run_source, lambda j: (j, cfg), failed, cfg, "source")
    held = [
        (j["lang"], j["id"])
        for j in jobs
        if j.get("heldout")
        and os.path.exists(
            os.path.join(out, "clean", j["lang"], j["id"] + ".json")
        )
    ]
    bad = _run(crossfilter, lambda h: (h[0], out, h[1]), held, cfg, "held")
    runs.append(round(time.time() - t0))
    with open(runs_path, "w") as f:
        json.dump(runs, f)
    failures = [j["key"] for j in failed] + ["/".join(b) for b in bad]
    m = manifest(cfg, jobs, failures, sum(runs))
    m["disk_bytes"] = _du(os.path.join(out, "clean"))
    with open(os.path.join(out, "manifest.json.part"), "w") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
    os.replace(
        os.path.join(out, "manifest.json.part"),
        os.path.join(out, "manifest.json"),
    )
    with open(os.path.join(out, "DONE"), "w") as f:
        f.write(f"{m['train_rows']} train rows\n")
    print(
        f"DONE: {m['train_rows']} train rows, {m['heldout_rows']} held out,"
        f" {m['disk_bytes'] / 1e9:.1f} GB, {m['wall_seconds']}s;"
        f" below floor: {m['below_floor']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
