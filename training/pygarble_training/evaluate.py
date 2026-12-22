"""Evaluate the bundle through reference.py (one thread, one text per call).

  python -m pygarble_training.evaluate CONFIG [--benchmark-dir DIR]

Writes RUN/report.json and prints tables: validation precision, recall, FPR
and F1 overall, per core language and romanised group (both labels), per
source role (clean rows), per generator and real source (positives) and
per clean augmentation; both models' validation numbers (stage 1 teacher
and this model, first window, from their hf_best/val.json); the held-out
real checks (DATA/realcheck: PAN-WVC-10 recall on junk and FPR on regular
edits, pdf-text-quality-bench P/R/FPR, ftfy in-the-wild score distribution);
expectations.jsonl pass rate (overall and per language) and failing rows;
ms per text (median over the first evaluate.speed_rows validation rows);
file sizes; pruning (overall and per language) and int8 agreement; the
real and generated shares of positives seen. When RUN/valid_standalone.jsonl
exists (held-out standalone frequent-token rows, all clean), their FPR
overall, per kind and per language, and the original validation set with
them appended.

A config with a `linear` section evaluates the linear n-gram model of
RUN/ngram_classifier.{bin,json} instead, through linear.Scorer (pure
Python); its fits replace the models' numbers and there is no pruning.

--benchmark-dir DIR: also the capture rate on benchmark A and precision,
recall and FPR on benchmark B overall and per language. The loaders mirror
paper/scripts/benchmark/data.py (same files and row rules) except that B
keeps every language. Never run during development: the lead runs it once
on the final bundle.
"""

import argparse
import collections
import csv
import io
import json
import os
import time
from pathlib import Path

import numpy as np

from . import ROOT, data_dir, is_reported, load_config, resolve, run_dir
from .reference import Scorer

A_FILE = "kaggle-gibberish/Gibberish.xls"
B_SPLITS = ("train", "validation", "test")
B_LANGS = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "arabic": "ar",
    "hindi": "hi",
    "chinese": "zh",
}


def read_valid(cfg, limit=None):
    with open(data_dir(cfg, "valid.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def f1_report(labels, pred):
    labels, pred = np.asarray(labels), np.asarray(pred)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    neg = int((labels == 0).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "fpr": fp / neg if neg else 0.0,
    }


def group_metrics(rows, scores, key):
    groups = collections.defaultdict(list)
    for r, s in zip(rows, scores):
        k = key(r)
        if k is not None:
            groups[k].append((r["label"], int(s >= 0.5)))
    out = {}
    for k in sorted(groups):
        y, p = zip(*groups[k])
        m = f1_report(y, p)
        m.update(rows=len(y), positives=int(sum(y)), flagged=int(sum(p)))
        out[k] = m
    return out


def load_a(root):
    """Benchmark A as paper/scripts/benchmark/data.py loads it: every row
    junk; cp1252; stripped, empty dropped, first copy kept."""
    raw = (Path(root) / A_FILE).read_bytes().decode("cp1252")
    reader = csv.reader(io.StringIO(raw, newline=""))
    if next(reader) != ["Response", "Label"]:
        raise ValueError("unexpected header in dataset A")
    seen, out = set(), []
    for response, label in reader:
        if label != "1":
            raise ValueError(f"A: label {label!r}")
        text = response.strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def load_b(root):
    """Benchmark B, every language, all three splits: (text, label, lang).
    Row rules of data.py: text kept as given, empty-after-strip dropped."""
    out = []
    for split in B_SPLITS:
        path = Path(root) / "hf-sowmya15" / f"{split}.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for rec in csv.DictReader(handle):
                if not rec["text"].strip():
                    continue
                label = int(rec["label"])
                if label not in (0, 1):
                    raise ValueError(f"B {split}: label {label}")
                name = rec["language"].strip().lower()
                out.append((rec["text"], label, B_LANGS.get(name, name)))
    return out


def benchmark_report(root, score):
    """A: capture rate (every row is junk). B: P, R, FPR, F1 overall and
    per language. `score` maps a text to the gibberish probability."""
    a = load_a(root)
    b = load_b(root)
    flagged_a = [score(t) >= 0.5 for t in a]
    rows = [{"label": y, "lang": lang} for _t, y, lang in b]
    scores = [score(t) for t, _y, _l in b]
    rep_b = f1_report([y for _t, y, _l in b], [int(s >= 0.5) for s in scores])
    rep_b.update(rows=len(b), positives=sum(y for _t, y, _l in b))
    return {
        "A": {"rows": len(a), "capture": sum(flagged_a) / max(1, len(a))},
        "B": rep_b,
        "B_by_language": group_metrics(rows, scores, lambda r: r["lang"]),
    }


def realcheck(cfg, score):
    """The held-out real-world checks of DATA/realcheck."""
    out, d = {}, data_dir(cfg, "realcheck")
    if not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        sid = name.rsplit(".", 1)[0]
        with open(os.path.join(d, name), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        scores = [score(r["text"]) for r in rows]
        lab = [(r, s) for r, s in zip(rows, scores) if r["label"] in (0, 1)]
        rep = {"rows": len(rows)}
        if lab:
            y = [r["label"] for r, _s in lab]
            m = f1_report(y, [int(s >= 0.5) for _r, s in lab])
            m.update(positives=sum(y), negatives=len(y) - sum(y))
            rep.update(m)
            rep["by_language"] = group_metrics(
                [r for r, _s in lab], [s for _r, s in lab], lambda r: r["lang"]
            )
        if len(lab) < len(rows):
            un = [s for r, s in zip(rows, scores) if r["label"] not in (0, 1)]
            q = np.percentile(un, [10, 25, 50, 75, 90]).round(4).tolist()
            rep["unlabelled"] = {
                "rows": len(un),
                "flagged": float(np.mean(np.asarray(un) >= 0.5)),
                "quantiles_10_25_50_75_90": q,
                "histogram_10_bins": np.histogram(un, 10, (0, 1))[0].tolist(),
            }
        out[sid] = rep
    return out


def model_numbers(cfg):
    """hf_best/val.json of this run and of its stage 1 (cfg stage1)."""
    out = {}
    names = [cfg["name"]]
    if cfg.get("stage1"):
        names.insert(0, load_config(resolve(cfg["stage1"]))["name"])
    for name in names:
        p = os.path.join(ROOT, "runs", name, "hf_best", "val.json")
        if os.path.exists(p):
            with open(p) as f:
                out[name] = json.load(f)
    return out


def sizes(cfg):
    out = {}
    kind = model_kind(cfg)
    if kind == "subword":
        from .bigfit import zipped_size
        from .subword import BIN, META, TOKENIZER

        for f in (TOKENIZER, BIN, META):
            out[f] = os.path.getsize(run_dir(cfg, f))
        out[TOKENIZER + " (zipped)"] = zipped_size(run_dir(cfg, TOKENIZER))
        return out
    if kind == "ngram":
        from .linear import BIN, META

        for f in (BIN, META):
            out[f] = os.path.getsize(run_dir(cfg, f))
        return out
    for d in ("bundle", "onnx"):
        p = run_dir(cfg, d)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                out[f"{d}/{f}"] = os.path.getsize(os.path.join(p, f))
    return out


def rss():
    """Resident memory of this process (bytes; Linux), else None."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None


def model_kind(cfg):
    """ "subword", "ngram" (linear v1 to v3) or "transformer"."""
    if cfg.get("bigfit"):
        return cfg["bigfit"]["model"]
    return "ngram" if cfg.get("linear") else "transformer"


def make_scorer(cfg):
    kind = model_kind(cfg)
    if kind == "subword":
        from .subword import Scorer as SubwordScorer

        return SubwordScorer(run_dir(cfg))
    if kind == "ngram":
        from .linear import Scorer as LinearScorer

        return LinearScorer(run_dir(cfg))
    return Scorer(run_dir(cfg, "bundle"), threads=1)


def heldout_source(cfg, scorer):
    """FPR per core language on rows of the language's held-out corpus
    source (never trained on) next to in-distribution rows (held-out lines
    of its training sources), for this model and the evaluate.compare
    tables (scored on the same rows). -> report section or None."""
    p = cfg["bigfit"].get("test_rows") or run_dir(cfg, "heldout_rows.jsonl")
    done = run_dir(cfg, "bigfit.json")
    if os.path.exists(done):  # the file the fit drew or accepted
        with open(done) as f:
            p = json.load(f).get("test_rows") or p
    p = resolve(p)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    from .linear import Scorer as LinearScorer

    models = {cfg["name"]: scorer.score}
    for name, d in (cfg.get("evaluate", {}).get("compare") or {}).items():
        models[name] = LinearScorer(resolve(d)).score
    out = {"rows": len(rows), "models": {}}
    for name, score in models.items():
        flags = [score(r["text"]) >= 0.5 for r in rows]
        by = collections.defaultdict(lambda: {"heldout": [], "indist": []})
        for r, x in zip(rows, flags):
            by[r["lang"]][r["kind"]].append(x)
        langs = {}
        for lang in sorted(by):
            g = by[lang]
            langs[lang] = {
                f"{k}_{m}": (
                    (sum(g[k]) / len(g[k]) if g[k] else None)
                    if m == "fpr"
                    else len(g[k])
                )
                for k in ("heldout", "indist")
                for m in ("fpr", "rows")
            }
        ho = [x for r, x in zip(rows, flags) if r["kind"] == "heldout"]
        ind = [x for r, x in zip(rows, flags) if r["kind"] == "indist"]
        worst = sorted(
            (lg for lg in langs if langs[lg]["heldout_fpr"] is not None),
            key=lambda lg: -langs[lg]["heldout_fpr"],
        )[:5]
        out["models"][name] = {
            "heldout_fpr": sum(ho) / max(1, len(ho)),
            "indist_fpr": sum(ind) / max(1, len(ind)),
            "heldout_rows": len(ho),
            "indist_rows": len(ind),
            "worst5_heldout": {lg: langs[lg]["heldout_fpr"] for lg in worst},
            "by_language": langs,
        }
    return out


def table(title, groups, cols=("rows", "precision", "recall", "fpr", "f1")):
    lines = [title, " " * 26 + "".join(f"{c:>10}" for c in cols)]
    for k, m in groups.items():
        cells = "".join(
            f"{m[c]:>10d}" if isinstance(m[c], int) else f"{m[c]:>10.4f}"
            for c in cols
        )
        lines.append(f"{k[:26]:<26}{cells}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.evaluate")
    ap.add_argument("config")
    ap.add_argument("--benchmark-dir")
    a = ap.parse_args()
    cfg = load_config(a.config)
    e = cfg.get("evaluate", {})
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    kind = model_kind(cfg)
    rss0 = rss()
    scorer = make_scorer(cfg)
    scorer.score("warm up")
    rss1 = rss()
    rows = read_valid(cfg)
    scores, ms = [], []
    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        scores.append(scorer.score(r["text"]))
        if i < e.get("speed_rows", 2000):
            ms.append((time.perf_counter() - t0) * 1000)
    labels = [r["label"] for r in rows]
    overall = f1_report(labels, [int(s >= 0.5) for s in scores])
    overall["rows"] = len(rows)
    filtered = None
    if cfg.get("bigfit"):  # the same rows without benchmark texts
        from .bigfit import BenchmarkFilter

        bk = BenchmarkFilter(cfg)
        ok = [bk.key(r["text"]) not in bk.keys for r in rows]
        filtered = f1_report(
            [r["label"] for r, k in zip(rows, ok) if k],
            [int(x >= 0.5) for x, k in zip(scores, ok) if k],
        )
        filtered["rows"] = sum(ok)
        filtered["removed"] = len(rows) - sum(ok)

    def clean(f):
        return lambda r: f(r) if r["label"] == 0 else None

    report = {
        "validation": overall,
        "by_role": group_metrics(rows, scores, clean(lambda r: r["role"])),
        "by_generator": group_metrics(
            rows, scores, lambda r: r["tag"] if r["label"] == 1 else None
        ),
        "by_augmentation": group_metrics(
            rows, scores, clean(lambda r: r["tag"].split("+")[0])
        ),
        "by_core_language": group_metrics(
            rows,
            scores,
            lambda r: r["lang"] if is_reported(r["lang"]) else None,
        ),
        "by_language_clean": group_metrics(
            rows, scores, clean(lambda r: r["lang"])
        ),
        "models": model_numbers(cfg),
        "realcheck": realcheck(cfg, scorer.score),
        "ms_per_text": {
            "median": float(np.median(ms)),
            "p99": float(np.percentile(ms, 99)),
            "rows": len(ms),
        },
        "bytes": sizes(cfg),
        "rss_bytes": {"before_load": rss0, "after_load": rss1},
    }
    if filtered is not None:
        report["validation_benchmark_filtered"] = filtered
    sa_path = run_dir(cfg, "valid_standalone.jsonl")
    if cfg.get("bigfit", {}).get("standalone_valid"):
        sa_path = resolve(cfg["bigfit"]["standalone_valid"])
    if os.path.exists(sa_path):
        with open(sa_path, encoding="utf-8") as f:
            sa = [json.loads(line) for line in f]
        sa_scores = [scorer.score(r["text"]) for r in sa]
        flagged = [int(x >= 0.5) for x in sa_scores]
        both = f1_report(
            labels + [0] * len(sa),
            [int(x >= 0.5) for x in scores] + flagged,
        )
        both["rows"] = len(rows) + len(sa)
        report["standalone_valid"] = {
            "rows": len(sa),
            "fpr": sum(flagged) / max(1, len(sa)),
            "by_kind": group_metrics(sa, sa_scores, lambda r: r["tag"]),
            "by_language": group_metrics(sa, sa_scores, lambda r: r["lang"]),
            "with_validation": both,
        }
    with open(os.path.join(ROOT, "expectations.jsonl"), encoding="utf-8") as f:
        exp = [json.loads(line) for line in f if line.strip()]
    fails, exp_scores = [], []
    for r in exp:
        s = scorer.score(r["text"])
        exp_scores.append(s)
        if int(s >= 0.5) != r["label"]:
            fails.append({**r, "score": round(s, 4)})
    by_lang = collections.defaultdict(lambda: [0, 0])
    for r, s in zip(exp, exp_scores):
        g = by_lang[r.get("lang", "-")]
        g[0] += 1
        g[1] += int(s >= 0.5) == r["label"]
    report["expectations"] = {
        "rows": len(exp),
        "passed": len(exp) - len(fails),
        "rate": 1 - len(fails) / max(1, len(exp)),
        "by_language": {
            k: {"rows": n, "passed": ok}
            for k, (n, ok) in sorted(by_lang.items())
        },
        "failing": fails,
    }
    if cfg.get("bigfit"):
        m = scorer.meta
        report["models"] = {kind: m["metrics"]["fits"]}
        report[kind] = {
            k: v
            for k, v in m.items()
            if k not in ("metrics", "training", "sha256")
        }
        report[kind]["training"] = {
            k: v for k, v in m["training"].items() if k != "corpus"
        }
        report["int8_agree"] = m["metrics"]["int8_agree"]
        report["reference_check"] = m["metrics"]["reference_check"]
        report["heldout_source"] = heldout_source(cfg, scorer)
    elif kind == "ngram":
        m = scorer.meta
        report["models"] = {"linear": m["metrics"]["grid"]}
        report["linear"] = {
            k: m[k] for k in ("bits", "ngram_min", "ngram_max", "max_chars")
        }
        report["linear"].update(
            {k: v for k, v in m["training"].items() if k != "positives_seen"}
        )
        report["int8_agree"] = m["metrics"]["int8_agree"]
    else:
        with open(run_dir(cfg, "pruned", "prune.json")) as f:
            pr = json.load(f)
        report["prune_agree"] = pr["check"]["agree"]
        report["prune_agree_by_lang"] = pr["check"].get("agree_by_lang")
        report["prune_kept_pieces"] = pr["kept"]
        with open(run_dir(cfg, "bundle_gate.json")) as f:
            report["int8_agree"] = json.load(f)["agree"]
    shares = run_dir(cfg, "shares.json")
    if os.path.exists(shares):
        with open(shares) as f:
            report["positives_seen"] = json.load(f)
    if a.benchmark_dir:
        report["benchmark"] = benchmark_report(a.benchmark_dir, scorer.score)
    with open(run_dir(cfg, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    print(table("validation", {"all": overall}))
    print(table("clean rows by role (fpr)", report["by_role"]))
    print(table("gibberish by generator (recall)", report["by_generator"]))
    print(table("clean rows by augmentation (fpr)", report["by_augmentation"]))
    print(table("validation by core language", report["by_core_language"]))
    if "standalone_valid" in report:
        x = report["standalone_valid"]
        print(
            table(
                "validation + standalone rows", {"all": x["with_validation"]}
            )
        )
        print(table("standalone rows by kind (fpr)", x["by_kind"]))
    for name, m in report["models"].items():
        if isinstance(m, list):  # the linear model's fits
            for g in m:
                print(f"model {name}: " + json.dumps(g))
            continue
        print(f"model {name}: " + json.dumps({k: m[k] for k in sorted(m)}))
    for sid, m in report["realcheck"].items():
        print(
            f"realcheck {sid}: "
            + json.dumps({k: v for k, v in m.items() if k != "by_language"})
        )
    x = report["expectations"]
    print(f"expectations: {x['passed']}/{x['rows']} pass")
    for r in fails:
        print(
            f"  FAIL label {r['label']} score {r['score']:.3f} "
            f"[{r.get('note', '')}] {r['text'][:70]!r}"
        )
    print(
        f"ms per text: median {report['ms_per_text']['median']:.2f}, p99 "
        f"{report['ms_per_text']['p99']:.2f}"
    )
    for k, v in report["bytes"].items():
        print(f"  {k}: {v / 1e6:.1f} MB")
    if "prune_agree" in report:
        print(f"prune agreement {report['prune_agree']:.4%}")
    print(f"int8 agreement {report['int8_agree']:.4%}")
    for name, m in (
        (report.get("heldout_source") or {}).get("models", {}).items()
    ):
        print(
            f"held-out source FPR {name}: {m['heldout_fpr']:.4f} "
            f"(in-distribution {m['indist_fpr']:.4f}); worst "
            + json.dumps(m["worst5_heldout"])
        )
    if "benchmark" in report:
        print("benchmark", json.dumps(report["benchmark"]))


if __name__ == "__main__":
    main()
