"""The large clean corpus of the linear v3 model (configs/linear_v3.yaml).

  python -m pygarble_training.corpus CONFIG --exclude-texts FILE...

Sources (`corpus` in the config), each prepared into its own shard:
- Leipzig Corpora Collection sentence files (CC BY; downloads.wortschatz-
  leipzig.de/corpora/<name>.tar.gz, the `-sentences.txt` member; cached
  under corpus.raw_dir/leipzig and deleted once prepared unless
  corpus.keep_raw);
- Hub parquet files read by row group, anonymously: Wikipedia
  (wikimedia/wikipedia 20231101, CC BY-SA 3.0 / GFDL), FineWeb sample-10BT
  (English) and FineWeb-2 (ODC-By 1.0). Documents are split into
  paragraphs and sentences (at most corpus.max_per_doc per document; Thai,
  which has no sentence punctuation, into space-separated runs packed to
  at most 200 characters).

Every row is cleaned like sources.rows, kept if corpus.min_chars to
corpus.max_chars long, deduplicated within its source and dropped when its
normalised text (build_data.key) is a benchmark text (--exclude-texts, the
build_data rule: a source with more than build_data.MAX_MATCHES distinctive
matches is dropped whole), a text of the validation set or of the held-out
clean store (DATA/valid.jsonl, DATA/store_valid, also split into
sentences) or a held-out real check (DATA/realcheck). Shards:
CORPUS/shards/<id>/{text.bin, offsets.npy, keys.npy, stats.json}.

Finalise: rows are deduplicated across sources (config order); every row
equal to a row of a held-out source (`use: heldout`, a whole genre per
language, never trained on) is dropped from training; a hash-chosen
corpus.indist_share of training rows is held out as the in-distribution
check. CORPUS/shards/<id>/train.npy holds the training row ids, shuffled;
CORPUS/eval/{indist,heldout}.jsonl up to corpus.eval_rows rows per core
language; CORPUS/manifest.json; CORPUS/DONE.
"""

import argparse
import collections
import fnmatch
import json
import os
import re
import tarfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import CORE_LANGS, data_dir, load_config, resolve
from .build_data import MAX_MATCHES, exclusion_keys, key, match_size
from .sources import clean_text

LEIPZIG = "https://downloads.wortschatz-leipzig.de/corpora/"
LEIPZIG_LICENCE = (
    "CC BY (Leipzig Corpora Collection download terms, "
    "wortschatz.uni-leipzig.de/en/usage)"
)
WIKI_LICENCE = "CC-BY-SA-3.0 / GFDL"
FINEWEB_LICENCE = "ODC-By-1.0"
SENT = re.compile(r"(?<=[.!?।۔؟])\s+|(?<=[。！？])")


def sentences(text, lang, max_per_doc):
    """Sentences of a document (at most max_per_doc)."""
    out = []
    for para in (text or "").split("\n"):
        para = para.strip()
        if not para:
            continue
        if lang == "th":
            parts, cur = [], ""
            for seg in para.split():
                if cur and len(cur) + len(seg) + 1 > 200:
                    parts.append(cur)
                    cur = ""
                cur = f"{cur} {seg}".strip()
            if cur:
                parts.append(cur)
        else:
            parts = SENT.split(para)
        for s in parts:
            if s and s.strip():
                out.append(s)
                if len(out) >= max_per_doc:
                    return out
    return out


# --- sources -------------------------------------------------------------


def source_list(cfg):
    """The source specs of the config, in priority order: dicts with id,
    kind (leipzig/hf), lang, genre, licence, use (train/heldout), url and
    name (leipzig) or files (hf) and cap."""
    c = cfg["corpus"]
    out = []

    def leipzig(name, lang, use):
        genre = name.split("_")[1]
        out.append(
            {
                "id": f"leipzig_{name}",
                "kind": "leipzig",
                "name": name,
                "lang": lang,
                "genre": "news" if genre.startswith("news") else genre,
                "licence": LEIPZIG_LICENCE,
                "url": f"{LEIPZIG}{name}.tar.gz",
                "use": use,
                "cap": None,
            }
        )

    for lang, names in (c.get("leipzig_heldout") or {}).items():
        for name in [names] if isinstance(names, str) else names:
            leipzig(name, lang, "heldout")
    for lang, names in (c.get("leipzig") or {}).items():
        for name in names:
            leipzig(name, lang, "train")
    for sid, s in (c.get("hf") or {}).items():
        genre = s.get("genre", "web")
        out.append(
            {
                "id": sid,
                "kind": "hf",
                "files": s["files"],
                "lang": s["lang"],
                "genre": genre,
                "licence": s.get(
                    "licence",
                    WIKI_LICENCE if genre == "wikipedia" else FINEWEB_LICENCE,
                ),
                "url": "https://huggingface.co/" + s["files"].split("/*")[0],
                "use": s.get("use", "train"),
                "cap": s.get("cap"),
                "skip_files": s.get("skip_files", 0),
            }
        )
    return out


def leipzig_texts(spec, raw_dir, deadline):
    path = os.path.join(raw_dir, "leipzig", spec["name"] + ".tar.gz")
    # a download already running (a prefetch) is waited for, not repeated
    while os.path.exists(path + ".part") and time.time() < deadline:
        time.sleep(10)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(spec["url"], path + ".part")
        os.replace(path + ".part", path)
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            if m.name.endswith("-sentences.txt"):
                f = tar.extractfile(m)
                for line in f:
                    parts = line.decode("utf-8", "replace").split("\t", 1)
                    if len(parts) == 2:
                        yield parts[1]
                return
    raise RuntimeError(f"{path}: no sentences member")


def hf_texts(spec, max_per_doc):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=False)
    files = sorted(fs.glob(spec["files"]))[spec.get("skip_files", 0) :]
    if not files:
        raise RuntimeError(f"no files match {spec['files']}")
    for path in files:
        with fs.open(path, block_size=64 << 20) as f:
            for batch in pq.ParquetFile(f).iter_batches(
                columns=["text"], batch_size=1000
            ):
                for doc in batch.column(0).to_pylist():
                    yield from sentences(doc, spec["lang"], max_per_doc)


def _write_shard(d, texts, keys):
    data = "".join(texts).encode("utf-8")
    lens = np.fromiter(
        (len(t.encode("utf-8")) for t in texts), np.int64, len(texts)
    )
    offsets = np.zeros(len(texts) + 1, np.int64)
    np.cumsum(lens, out=offsets[1:])
    assert offsets[-1] == len(data)
    with open(os.path.join(d, "text.bin"), "wb") as f:
        f.write(data)
    np.save(os.path.join(d, "offsets.npy"), offsets)
    np.save(os.path.join(d, "keys.npy"), np.array(keys, np.uint64))


def prepare(spec, cfg, bench_path, excl_path):
    """One source -> its shard; -> (id, status)."""
    c = cfg["corpus"]
    d = os.path.join(resolve(c["dir"]), "shards", spec["id"])
    if os.path.exists(os.path.join(d, "stats.json")):
        return spec["id"], "cached"
    os.makedirs(d, exist_ok=True)
    bench = set(np.load(bench_path).tolist())
    excl = set(np.load(excl_path).tolist())
    lo, hi = c.get("min_chars", 10), c.get("max_chars", 500)
    cap = spec["cap"] or float("inf")
    raw_dir = resolve(c.get("raw_dir", os.path.join(c["dir"], "raw")))
    deadline = time.time() + c.get("source_limit_s", 1800)
    t0, read, timed_out = time.time(), 0, False
    seen, texts, keys = set(), [], []
    matches, excluded = {}, 0
    if spec["kind"] == "leipzig":
        it = leipzig_texts(spec, raw_dir, deadline)
    else:
        it = hf_texts(spec, c.get("max_per_doc", 30))
    for raw in it:
        read += 1
        if read % 4096 == 0 and time.time() > deadline:
            timed_out = True
            break
        text = clean_text(raw)
        if not lo <= len(text) <= hi:
            continue
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:  # lone surrogates
            continue
        k = key(text)
        if k in seen:
            continue
        seen.add(k)
        if k in bench:
            matches[k] = match_size(text)
            continue
        if k in excl:
            excluded += 1
            continue
        texts.append(text)
        keys.append(k)
        if len(texts) >= cap:
            break
    _write_shard(d, texts, keys)
    stats = {
        **{k: v for k, v in spec.items() if k not in ("cap", "skip_files")},
        "cap": spec["cap"],
        "read": read,
        "rows": len(texts),
        "benchmark_matches": len(matches),
        "match_sizes": sorted(matches.values()),
        "validation_matches": excluded,
        "timed_out": timed_out,
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(d, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    if spec["kind"] == "leipzig" and not c.get("keep_raw"):
        p = os.path.join(raw_dir, "leipzig", spec["name"] + ".tar.gz")
        if os.path.exists(p):
            os.remove(p)
    print(
        f"[{spec['id']}] {len(texts)} rows, {len(matches)} benchmark "
        f"matches, {excluded} validation matches, {stats['seconds']}s"
        + (" (timed out)" if timed_out else ""),
        flush=True,
    )
    return spec["id"], "built"


class Shard:
    """A prepared source: rows by index, memory-mapped."""

    def __init__(self, path):
        self.path = path
        self.offsets = np.load(os.path.join(path, "offsets.npy"), "r")
        size = os.path.getsize(os.path.join(path, "text.bin"))
        self.text_bin = (
            np.memmap(os.path.join(path, "text.bin"), np.uint8, "r")
            if size
            else None
        )
        with open(os.path.join(path, "stats.json"), encoding="utf-8") as f:
            self.stats = json.load(f)

    def __len__(self):
        return len(self.offsets) - 1

    def text(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return bytes(self.text_bin[a:b]).decode("utf-8")


# --- exclusion sets ------------------------------------------------------


def validation_keys(cfg, max_per_doc):
    """Keys of the validation texts, the held-out clean store and the
    held-out real checks, whole and split into sentences."""
    from .dataset import Store

    keys = set()

    def add(text, lang):
        keys.add(key(text))
        for s in sentences(text, lang, 10**6):
            keys.add(key(clean_text(s)))

    with open(data_dir(cfg, "valid.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            add(r["text"], r.get("lang", ""))
    sv = Store(data_dir(cfg, "store_valid"))
    for i in range(len(sv)):
        add(sv.text(i), sv.lang_of(i))
    rc = data_dir(cfg, "realcheck")
    if os.path.isdir(rc):
        for name in sorted(os.listdir(rc)):
            with open(os.path.join(rc, name), encoding="utf-8") as f:
                for line in f:
                    keys.add(key(json.loads(line)["text"]))
    return keys


# --- finalise ------------------------------------------------------------


def finalise(cfg, specs, bench_files, n_bench):
    c = cfg["corpus"]
    root = resolve(c["dir"])
    min_chars = cfg["data"].get("match_min_chars", 25)
    min_words = cfg["data"].get("match_min_words", 4)
    stats, shards = [], {}
    for spec in specs:
        p = os.path.join(root, "shards", spec["id"])
        if not os.path.exists(os.path.join(p, "stats.json")):
            continue
        sh = Shard(p)
        s = dict(sh.stats)
        sizes = s.pop("match_sizes", [])
        s["distinctive_matches"] = sum(
            ch >= min_chars and w >= min_words for ch, w in sizes
        )
        s["dropped"] = s["distinctive_matches"] > MAX_MATCHES
        stats.append(s)
        if not s["dropped"]:
            shards[spec["id"]] = sh
    # held-out sources first: their keys never enter training
    held = [s for s in stats if s["use"] == "heldout" and not s["dropped"]]
    train = [s for s in stats if s["use"] == "train" and not s["dropped"]]

    def keys_of(s):
        return np.load(os.path.join(shards[s["id"]].path, "keys.npy"))

    held_keys = np.unique(
        np.concatenate([keys_of(s) for s in held] + [np.zeros(0, np.uint64)])
    )
    # first occurrence over all training sources, in config order
    all_k = np.concatenate([keys_of(s) for s in train])
    _, first = np.unique(all_k, return_index=True)
    fresh_all = np.zeros(len(all_k), bool)
    fresh_all[first] = True
    in_held = np.isin(all_k, held_keys)
    fresh_all &= ~in_held
    del all_k, first
    rng = np.random.default_rng(cfg["seed"])
    share = c.get("indist_share", 0.0025)
    eval_rows = c.get("eval_rows", 5000)
    indist = collections.defaultdict(list)
    at = 0
    for s in train:
        sh = shards[s["id"]]
        k = keys_of(s)
        fresh = fresh_all[at : at + len(k)]
        s["heldout_overlap"] = int(in_held[at : at + len(k)].sum())
        at += len(k)
        hold = ((k >> np.uint64(20)) % np.uint64(1000000)) < int(share * 1e6)
        ids = np.flatnonzero(fresh & ~hold)
        rng.shuffle(ids)
        np.save(os.path.join(sh.path, "train.npy"), ids.astype(np.int64))
        s["kept"] = int(len(ids))
        s["indist"] = int((fresh & hold).sum())
        for i in np.flatnonzero(fresh & hold):
            indist[s["lang"]].append((s["id"], int(i)))
        print(f"[{s['id']}] kept {s['kept']}, in-dist {s['indist']}")
    os.makedirs(os.path.join(root, "eval"), exist_ok=True)

    def write_eval(name, groups):
        n = 0
        with open(
            os.path.join(root, "eval", name), "w", encoding="utf-8"
        ) as f:
            for lang in sorted(groups):
                g = groups[lang]
                pick = rng.choice(
                    len(g), min(eval_rows, len(g)), replace=False
                )
                for j in sorted(pick.tolist()):
                    sid, i = g[j]
                    rec = {
                        "text": shards[sid].text(i),
                        "label": 0,
                        "lang": lang,
                        "source": sid,
                        "genre": shards[sid].stats["genre"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
        return n

    heldout = collections.defaultdict(list)
    for s in held:
        sh = shards[s["id"]]
        k = np.load(os.path.join(sh.path, "keys.npy"))
        _, first = np.unique(k, return_index=True)
        heldout[s["lang"]] += [(s["id"], int(i)) for i in np.sort(first)]
        s["kept"] = int(len(first))
    n_in = write_eval("indist.jsonl", indist)
    n_out = write_eval("heldout.jsonl", heldout)
    by_lang = collections.Counter()
    for s in train:
        by_lang[s["lang"]] += s["kept"]
    manifest = {
        "config": os.path.basename(cfg["_path"]),
        "exclusion": {
            "files": [os.path.basename(p) for p in bench_files],
            "texts": n_bench,
            "max_matches_per_source": MAX_MATCHES,
            "match_min_chars": min_chars,
            "match_min_words": min_words,
            "rows_dropped": sum(s["benchmark_matches"] for s in stats),
            "sources_dropped": [s["id"] for s in stats if s["dropped"]],
            "validation_rows_dropped": sum(
                s["validation_matches"] for s in stats
            ),
        },
        "sources": stats,
        "train_rows": int(sum(by_lang.values())),
        "train_rows_by_language": dict(by_lang.most_common()),
        "core_below_2M": sorted(
            lang for lang in CORE_LANGS if by_lang[lang] < 2_000_000
        ),
        "eval": {"indist": n_in, "heldout": n_out},
        "heldout_sources": {s["lang"]: s["id"] for s in held},
    }
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    open(os.path.join(root, "DONE"), "w").close()
    print(json.dumps(manifest["train_rows_by_language"]), flush=True)
    print(
        "train rows",
        manifest["train_rows"],
        "core below 2M:",
        manifest["core_below_2M"],
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.corpus")
    ap.add_argument("config")
    ap.add_argument("--exclude-texts", nargs="+", required=True)
    ap.add_argument("--only", nargs="*", help="source ids (glob)")
    a = ap.parse_args()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ.pop("HF_TOKEN", None)
    cfg = load_config(a.config)
    c = cfg["corpus"]
    root = resolve(c["dir"])
    if os.path.exists(os.path.join(root, "DONE")):
        print(f"{root}: already built")
        return
    os.makedirs(root, exist_ok=True)
    t0 = time.time()
    bench = exclusion_keys(a.exclude_texts)
    bench_path = os.path.join(root, "bench_keys.npy")
    np.save(bench_path, np.array(sorted(bench), np.uint64))
    excl_path = os.path.join(root, "valid_keys.npy")
    if not os.path.exists(excl_path):
        vk = validation_keys(cfg, c.get("max_per_doc", 30))
        np.save(excl_path, np.array(sorted(vk), np.uint64))
    print(
        f"{len(bench)} benchmark texts; validation keys ready "
        f"({time.time() - t0:.0f} s)",
        flush=True,
    )
    specs = source_list(cfg)
    todo = specs
    if a.only:
        todo = [
            s
            for s in specs
            if any(fnmatch.fnmatch(s["id"], p) for p in a.only)
        ]
    # Leipzig is slow per connection: interleave so the Hub sources run
    # alongside the Leipzig downloads
    lz = [s for s in todo if s["kind"] == "leipzig"]
    hf = [s for s in todo if s["kind"] != "leipzig"]
    order = [x for pair in zip(lz, hf) for x in pair]
    order += lz[len(hf) :] + hf[len(lz) :]
    failed = []
    with ProcessPoolExecutor(c.get("workers", 8)) as ex:
        futs = {
            ex.submit(prepare, s, cfg, bench_path, excl_path): s["id"]
            for s in order
        }
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:  # left out and listed
                failed.append(f"{futs[fut]}: {e!r}")
                print(f"[{futs[fut]}] FAILED {e!r}", flush=True)
    print(
        f"sources prepared in {time.time() - t0:.0f} s; failed: {failed}",
        flush=True,
    )
    if a.only:
        return
    finalise(cfg, specs, a.exclude_texts, len(bench))
    with open(os.path.join(root, "manifest.json")) as f:
        m = json.load(f)
    m["failed"] = failed
    m["seconds"] = round(time.time() - t0)
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
