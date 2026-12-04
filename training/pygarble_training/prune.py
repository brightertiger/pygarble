"""Vocabulary pruning: slice the embedding rows to the kept pieces and write
the model next to a tokenizer.json with the ids remapped (ids keep their
order, so the special tokens keep theirs).

  python -m pygarble_training.prune CONFIG

Kept: every piece of prune.clean_rows training rows and of prune.stream_rows
rows of the training stream (augmented clean rows and generated gibberish,
encoded the way training encodes), every added or special token, every
single-character piece (with or without the word-start marker), the
byte-fallback pieces, the pieces of every real positive and the `top` most
likely pieces (Unigram score), top from prune.tops.
Dropping pieces never changes the best Unigram segmentation of a text whose
pieces are all kept, so such text encodes exactly as before.

Gate: the CONTRACT.md decision (score >= 0.5) of the pruned model equals the
unpruned model's on at least prune.min_agree of the validation rows and on
at least prune.min_agree_lang of the rows of every core language; else the
next, larger top of prune.tops is tried. Rows
whose (remapped) ids are equal get identical logits, so only the rows whose
encoding changed run through both models. RUN/pruned/prune.json gets the
counts; exit status 1 below the gate.
"""

import argparse
import collections
import json
import os
import random
import shutil
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import CORE_LANGS, data_dir, load_config, run_dir
from .dataset import Encoder, Store, pool_batches
from .evaluate import read_valid
from .torchscore import TorchScorer, encoder_args, load_model

BATCH = 4096


def seen_pieces(cfg, tok, size):
    p, seen = cfg["prune"], np.zeros(size, bool)
    store = Store(data_dir(cfg, "store"))
    rng = random.Random(f"{cfg['seed']}:prune")
    n = min(len(store), p["clean_rows"])
    idx = rng.sample(range(len(store)), n)
    for a in range(0, n, BATCH):
        texts = [store.text(i) for i in idx[a : a + BATCH]]
        for e in tok.encode_batch(texts, add_special_tokens=False):
            seen[e.ids] = True
    pos_path = data_dir(cfg, "positives")
    if os.path.exists(os.path.join(pos_path, "offsets.npy")):
        pos = Store(pos_path)
        for a in range(0, len(pos), BATCH):
            texts = [pos.text(i) for i in range(a, min(len(pos), a + BATCH))]
            for e in tok.encode_batch(texts, add_special_tokens=False):
                seen[e.ids] = True
    enc = Encoder(*encoder_args(cfg, run_dir(cfg, "base_tokenizer.json")))
    t, rows, pool = cfg["train"], 0, 10**9  # pools training never reaches
    while rows < p["stream_rows"]:
        for b in pool_batches(
            pool, store, enc, t["batch"], 4, cfg["seed"], t["p_augment"]
        ):
            seen[b["input_ids"].ravel()] = True
            rows += len(b["input_ids"])
        pool += 1
    print(
        f"{n} clean rows and {rows} stream rows: {int(seen.sum())} pieces",
        flush=True,
    )
    return seen


def prune_tokenizer(t, seen, top=0):
    """Remap tokenizer.json `t` in place to the kept pieces; -> kept old ids
    (sorted)."""
    m = t["model"]
    if m["type"] != "Unigram":
        raise SystemExit(f"cannot prune a {m['type']} tokenizer")
    vocab = [p for p, _ in m["vocab"]]
    likely = np.argsort([-s for _, s in m["vocab"]], kind="stable")
    keep = seen[: len(vocab)].copy()
    keep[likely[:top]] = True
    for a in t["added_tokens"]:
        keep[a["id"]] = True
    for i, piece in enumerate(vocab):
        byte = piece.startswith("<0x") and len(piece) == 6
        if len(piece.lstrip("▁")) <= 1 or byte:
            keep[i] = True
    old = np.flatnonzero(keep)
    new = {int(o): n for n, o in enumerate(old)}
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
        else:
            raise SystemExit(f"post-processor {pp['type']} is not handled")
    t["truncation"], t["padding"] = None, None
    return old


def prune(cfg, out, seen, top):
    best = run_dir(cfg, "hf_best")
    t = json.load(open(os.path.join(best, "tokenizer.json"), encoding="utf-8"))
    model = load_model(best)
    emb = model.get_input_embeddings()
    old = prune_tokenizer(t, seen, top)
    new = {int(o): n for n, o in enumerate(old)}
    emb.weight = torch.nn.Parameter(
        emb.weight.data[torch.as_tensor(old)].clone()
    )
    emb.num_embeddings = len(old)
    if emb.padding_idx is not None:
        emb.padding_idx = new[emb.padding_idx]
    model.config.vocab_size = len(old)
    for k in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if isinstance(getattr(model.config, k, None), int):
            setattr(model.config, k, new[getattr(model.config, k)])
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    Tokenizer.from_str(json.dumps(t)).save(os.path.join(tmp, "tokenizer.json"))
    for f in ("temperature.json", "val.json"):
        shutil.copy(os.path.join(best, f), tmp)
    np.save(os.path.join(tmp, "kept_ids.npy"), old)
    return tmp, {
        "vocab": len(seen),
        "seen": int(seen.sum()),
        "top": top,
        "kept": len(old),
    }


def check(cfg, best, pruned, old):
    """Decisions of both models on the validation rows."""
    remap = np.full(int(old.max()) + 1, -1)
    remap[old] = np.arange(len(old))
    temp = json.load(open(os.path.join(best, "temperature.json")))
    args = (
        temp["temperature"],
        cfg["model"]["max_length"],
        cfg["bundle"]["max_chars"],
    )
    a, b = TorchScorer(best, *args), TorchScorer(pruned, *args)
    rows = read_valid(cfg)
    changed = flips = 0
    n_lang, flips_lang = collections.Counter(), collections.Counter()
    for r in rows:
        n_lang[r["lang"]] += 1
        ia, ib = a.encode(r["text"]), b.encode(r["text"])
        ra = remap[ia].tolist() if ia else []
        if ra == ib:
            continue
        changed += 1
        if (a.score(r["text"], ia) >= 0.5) != (b.score(r["text"], ib) >= 0.5):
            flips += 1
            flips_lang[r["lang"]] += 1
    by_lang = {
        lang: 1 - flips_lang[lang] / n_lang[lang]
        for lang in CORE_LANGS
        if n_lang[lang]
    }
    return {
        "rows": len(rows),
        "ids_changed": changed,
        "decisions_changed": flips,
        "agree": 1 - flips / max(1, len(rows)),
        "agree_by_lang": by_lang,
        "rows_by_lang": {lang: n_lang[lang] for lang in by_lang},
    }


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.prune")
    ap.add_argument("config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    p, out, best = (
        cfg["prune"],
        run_dir(cfg, "pruned"),
        run_dir(cfg, "hf_best"),
    )
    tok = Tokenizer.from_file(os.path.join(best, "tokenizer.json"))
    seen = seen_pieces(cfg, tok, tok.get_vocab_size())
    tops = p.get("tops") or [p["top"]]
    for top in tops:
        tmp, rep = prune(cfg, out, seen, top)
        rep["check"] = check(
            cfg, best, tmp, np.load(os.path.join(tmp, "kept_ids.npy"))
        )
        rep["min_agree"] = p["min_agree"]
        rep["min_agree_lang"] = p.get("min_agree_lang", 0.995)
        low = {
            lang: v
            for lang, v in rep["check"]["agree_by_lang"].items()
            if v < rep["min_agree_lang"]
        }
        rep["languages_below"] = low
        rep["passed"] = rep["check"]["agree"] >= rep["min_agree"] and not low
        with open(os.path.join(tmp, "prune.json"), "w") as f:
            json.dump(rep, f, indent=1)
        print("prune", json.dumps(rep), flush=True)
        if rep["passed"]:
            break
        print(f"gate failed with top {top}; keeping more pieces", flush=True)
    if not rep["passed"]:
        sys.exit(
            f"pruning changes {1 - rep['check']['agree']:.3%} of the "
            f"validation decisions (gate {rep['min_agree']:.1%}, per "
            f"language {rep['min_agree_lang']:.1%}, below: {low}); raise "
            f"prune.tops. Pruned model left in {tmp}"
        )
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
