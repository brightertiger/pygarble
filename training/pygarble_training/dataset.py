"""The clean-row store and the training batch stream.

Store: a directory holding text.bin (UTF-8 rows back to back), offsets.npy
(int64, rows + 1), role.npy / lang.npy / source.npy (small ints into
vocab.json). Memory-mapped, so DataLoader workers
share it.

Batches: half clean rows (augmented with probability p_augment), half
positives: real ones (RealMix, at the share train.real_mix computes) and
generated gibberish. Each pool of `pool_batches` batches is drawn from its
own seeded generator; within a pool both halves are sorted by length and
paired chunk by chunk, so a batch holds rows of similar length (bucketing)
and is still half clean, half gibberish.

Drawn rows (generated, augmented, standalone, real) equal to a benchmark text
(exclude_keys.json of the data build) are drawn again (Exclusion).
"""

import collections
import json
import os
import random

import numpy as np

from . import generators

ROLES = ("informal", "prose", "short", "multilingual", "hardneg")


class Store:
    def __init__(self, path):
        self.path = path
        self.offsets = np.load(
            os.path.join(path, "offsets.npy"), mmap_mode="r"
        )
        self.text_bin = (
            np.memmap(os.path.join(path, "text.bin"), dtype=np.uint8, mode="r")
            if os.path.getsize(os.path.join(path, "text.bin"))
            else None
        )
        for k in ("role", "lang", "source"):
            setattr(self, k, np.load(os.path.join(path, f"{k}.npy"), "r"))
        with open(os.path.join(path, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        self._lang_idx = None

    def __len__(self):
        return len(self.offsets) - 1

    def text(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return bytes(self.text_bin[a:b]).decode("utf-8")

    def row(self, i):
        v = self.vocab
        return {
            "text": self.text(i),
            "role": v["role"][int(self.role[i])],
            "lang": v["lang"][int(self.lang[i])],
            "source": v["source"][int(self.source[i])],
        }

    def lang_of(self, i):
        return self.vocab["lang"][int(self.lang[i])]

    def lang_index(self):
        if self._lang_idx is None:
            lang = np.asarray(self.lang)
            self._lang_idx = {
                v: np.flatnonzero(lang == k)
                for k, v in enumerate(self.vocab["lang"])
                if (lang == k).any()
            }
        return self._lang_idx


def write_store(path, rows):
    """rows: iterable of dicts with text, role, lang, source."""
    os.makedirs(path, exist_ok=True)
    vocab = {"role": list(ROLES), "lang": [], "source": []}
    index = {k: {v: i for i, v in enumerate(vocab[k])} for k in vocab}
    offsets, meta = [0], {"role": [], "lang": [], "source": []}
    with open(os.path.join(path, "text.bin"), "wb") as f:
        for r in rows:
            data = r["text"].encode("utf-8")
            f.write(data)
            offsets.append(offsets[-1] + len(data))
            for k in ("role", "lang", "source"):
                if r[k] not in index[k]:
                    index[k][r[k]] = len(vocab[k])
                    vocab[k].append(r[k])
                meta[k].append(index[k][r[k]])
    np.save(os.path.join(path, "offsets.npy"), np.array(offsets, np.int64))
    for k in ("role", "lang", "source"):
        np.save(os.path.join(path, f"{k}.npy"), np.array(meta[k], np.uint16))
    with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    return len(offsets) - 1


def store_context(store, rng, n_rows=3000):
    """A generators context over `n_rows` clean store rows (text, lang):
    half drawn uniformly, half spread evenly over the languages."""
    n = len(store)
    if not n:
        return generators.build_context(rng, [])
    by_lang = store.lang_index()
    idx = [rng.randrange(n) for _ in range(n_rows // 2)]
    langs = sorted(by_lang)
    for k in range(n_rows - len(idx)):
        pool = by_lang[langs[k % len(langs)]]
        idx.append(int(pool[rng.randrange(len(pool))]))
    rows = [(store.text(i), store.lang_of(i)) for i in idx]
    return generators.build_context(rng, rows)


class Exclusion:
    """The benchmark keys (build_data.key) that no drawn row may have:
    short mashes such as `sdfghjkl` equal a benchmark text by chance.
    `counts` records the redraws per kind of row, the rows given up on
    (`<kind>:dropped`) and those `rows` took out (`<name>:removed`)."""

    TRIES = 20

    def __init__(self, keys=()):
        self.keys = frozenset(keys)
        self.counts = collections.Counter()

    @classmethod
    def load(cls, path):
        """From exclude_keys.json; a missing file is an error, never an
        empty filter."""
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def redrawn(self):
        return sum(n for k, n in self.counts.items() if ":" not in k)

    def hit(self, text):
        from .build_data import key  # build_data imports this module

        return bool(self.keys) and key(text) in self.keys

    def draw(self, make, kind, required=False):
        """The first `make()` whose text (its first item) is no benchmark
        text. After TRIES hits: None, or an error if the caller needs a
        fixed number of rows (`required`)."""
        for _ in range(self.TRIES):
            out = make()
            if not self.hit(out[0]):
                return out
            self.counts[kind] += 1
        if required:
            raise RuntimeError(
                f"{self.TRIES} draws in a row matched a benchmark text: "
                f"{out[0]!r}"
            )
        self.counts[kind + ":dropped"] += 1
        return None

    def rows(self, rows, name):
        """Rows ({"text", ...}) without benchmark texts."""
        keep = [r for r in rows if not self.hit(r["text"])]
        self.counts[name + ":removed"] += len(rows) - len(keep)
        return keep


def gibberish(rng, ctx, weights=None):
    """generators.gibberish as (text, generator, lang)."""
    out = generators.gibberish(rng, ctx, weights)
    return out if len(out) == 3 else (out[0], out[1], "und")


class RealMix:
    """Real positives drawn at probability p, source by weight."""

    def __init__(self, mix):
        self.store = Store(mix["path"])
        self.p = mix["p"]
        names = self.store.vocab["source"]
        src = np.asarray(self.store.source)
        self.sources, self.w, self.idx = [], [], []
        for s, w in mix["weights"].items():
            if w > 0 and s in names:
                self.sources.append(s)
                self.w.append(w)
                self.idx.append(np.flatnonzero(src == names.index(s)))

    def draw(self, rng):
        k = rng.choices(range(len(self.sources)), weights=self.w)[0]
        i = int(self.idx[k][rng.randrange(len(self.idx[k]))])
        return self.store.text(i), "real:" + self.sources[k]


def make_rows(
    rng,
    store,
    n_clean,
    n_gib,
    p_augment,
    weights=None,
    real=None,
    standalone=None,
    exclusion=None,
):
    """(text, label, tag) rows: clean store rows (some augmented; a share
    standalone.p replaced by standalone frequent-token rows), real
    positives (RealMix, at its share) and generated gibberish. Drawn rows
    go through `exclusion` (an Exclusion) if given; a batch needs the exact
    counts, so none is dropped."""
    ex = exclusion if exclusion is not None else Exclusion()
    ctx = store_context(store, rng)
    out = []
    for _ in range(n_clean):
        if standalone is not None and rng.random() < standalone.p:
            text, tag, _lang = ex.draw(
                lambda: standalone.draw(rng), "standalone", required=True
            )
            out.append((text, 0, tag))
            continue
        text = store.text(rng.randrange(len(store)))
        tag = "none"
        if rng.random() < p_augment:
            source = text
            got = ex.draw(lambda: generators.augment(rng, source), "augmented")
            if got is not None:  # else the row stays unaugmented
                text, tag = got
        out.append((text, 0, tag))
    for _ in range(n_gib):
        if real is not None and real.sources and rng.random() < real.p:
            text, tag = ex.draw(lambda: real.draw(rng), "real", required=True)
        else:
            text, tag, _lang = ex.draw(
                lambda: gibberish(rng, ctx, weights),
                "generated",
                required=True,
            )
        out.append((text, 1, tag))
    return out


def real_mix(path, r, steps, batch):
    """Share of real positives among the positives seen in `steps` batches
    and the weight of each real source. `path`: the positives store; `r`:
    the train.real config. Aim at r["share"] of positives, upsample no
    source more than r["max_upsample"] times, cap each source of r["caps"]
    (e.g. dga: 0.05) at that share of positives seen. Water filling: every
    source gets the same multiple of its size until its cap.
    -> (record for shares.json, mix for batch_stream or None)."""
    seen = steps * (batch // 2)
    out = {"positives_seen": seen, "target_share": r.get("share", 0.0)}
    if not os.path.exists(os.path.join(path, "offsets.npy")):
        out.update(real_share=0.0, generated_share=1.0, sources={})
        return out, None
    store = Store(path)
    counts = np.bincount(np.asarray(store.source), minlength=1)
    names = store.vocab["source"]
    n = {names[i]: int(c) for i, c in enumerate(counts) if c}
    caps = {}
    for s, k in n.items():
        caps[s] = r.get("max_upsample", 20) * k
        if s in (r.get("caps") or {}):
            caps[s] = min(caps[s], r["caps"][s] * seen)
    target = r.get("share", 0.0) * seen
    alloc = dict(caps)
    if sum(caps.values()) > target:
        lo, hi = 0.0, max(caps[s] / n[s] for s in n)
        for _ in range(100):
            lam = (lo + hi) / 2
            got = sum(min(caps[s], lam * n[s]) for s in n)
            lo, hi = (lam, hi) if got < target else (lo, lam)
        alloc = {s: min(caps[s], lo * n[s]) for s in n}
    total = sum(alloc.values())
    out["real_share"] = total / max(1, seen)
    out["generated_share"] = 1 - out["real_share"]
    out["sources"] = {
        s: {
            "rows": n[s],
            "seen": round(alloc[s]),
            "upsample": round(alloc[s] / n[s], 2),
            "share_of_positives": round(alloc[s] / max(1, seen), 5),
        }
        for s in n
    }
    mix = {
        "path": path,
        "p": out["real_share"],
        "weights": {s: alloc[s] / total for s in n} if total else {},
    }
    return out, (mix if total else None)


class Encoder:
    """The contract's piece encoding: no special tokens from the tokenizer,
    [cls] + first max_length - 2 pieces + [sep]."""

    def __init__(self, tokenizer_path, max_length, cls_id, sep_id, pad_id):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(tokenizer_path)
        self.tok.no_truncation()
        self.tok.no_padding()
        self.w, self.cls, self.sep, self.pad = (
            max_length - 2,
            cls_id,
            sep_id,
            pad_id,
        )

    def ids(self, texts):
        encs = self.tok.encode_batch(list(texts), add_special_tokens=False)
        return [[self.cls] + e.ids[: self.w] + [self.sep] for e in encs]

    def pad_batch(self, seqs):
        n = max(len(s) for s in seqs)
        ids = np.full((len(seqs), n), self.pad, np.int64)
        mask = np.zeros((len(seqs), n), np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
            mask[i, : len(s)] = 1
        return ids, mask


def pool_batches(
    pool,
    store,
    encoder,
    batch,
    n_batches,
    seed,
    p_augment,
    real=None,
    standalone=None,
    exclusion=None,
):
    """The batches of one pool, as dicts of numpy arrays."""
    rng = random.Random(f"{seed}:pool:{pool}")
    half = batch // 2
    rows = make_rows(
        rng,
        store,
        half * n_batches,
        half * n_batches,
        p_augment,
        real=real,
        standalone=standalone,
        exclusion=exclusion,
    )
    ids = encoder.ids(r[0] for r in rows)
    clean = sorted(range(half * n_batches), key=lambda i: len(ids[i]))
    gib = sorted(
        range(half * n_batches, 2 * half * n_batches),
        key=lambda i: len(ids[i]),
    )
    order = list(range(n_batches))
    rng.shuffle(order)
    for b in order:
        idx = clean[b * half : (b + 1) * half] + gib[b * half : (b + 1) * half]
        x, m = encoder.pad_batch([ids[i] for i in idx])
        y = np.array([rows[i][1] for i in idx], np.int64)
        yield {"input_ids": x, "attention_mask": m, "labels": y}


def batch_stream(
    store_path,
    encoder_args,
    batch,
    seed,
    start_step,
    n_batches,
    p_augment,
    real=None,
    standalone=None,
    exclude_path=None,
    redraws=None,
):
    """An endless torch IterableDataset of training batches. Worker w takes
    pools w, w + W, ...; a resumed run starts at the pool of its step.
    `exclude_path`: exclude_keys.json; `redraws`: a shared
    multiprocessing.Value the workers add their redraw counts to.
    `real`: {"path", "p", "weights"} of the real positives (train.real_mix).
    `standalone`: {"path", "p"} of the standalone frequent-token rows
    (standalone.ensure_tables).
    """
    import torch
    from torch.utils.data import IterableDataset, get_worker_info

    class Stream(IterableDataset):
        def __iter__(self):
            info = get_worker_info()
            w, n_workers = (info.id, info.num_workers) if info else (0, 1)
            store = Store(store_path)
            encoder = Encoder(*encoder_args)
            mix = RealMix(real) if real else None
            sa = None
            if standalone:
                from .standalone import Standalone

                sa = Standalone(standalone["path"], standalone["p"])
            ex = Exclusion.load(exclude_path) if exclude_path else None
            pool = start_step // n_batches + w
            while True:
                for b in pool_batches(
                    pool,
                    store,
                    encoder,
                    batch,
                    n_batches,
                    seed,
                    p_augment,
                    mix,
                    sa,
                    ex,
                ):
                    yield {k: torch.from_numpy(v) for k, v in b.items()}
                if redraws is not None and ex is not None and ex.redrawn:
                    with redraws.get_lock():
                        redraws.value += ex.redrawn
                    ex.counts.clear()
                pool += n_workers

    return Stream()
