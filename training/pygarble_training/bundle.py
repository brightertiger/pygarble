"""Write the bundle of CONTRACT.md from the int8 model.

  python -m pygarble_training.bundle CONFIG

RUN/bundle: model.onnx (RUN/onnx/model.int8.onnx), tokenizer.json (RUN/pruned,
no truncation, no padding) and pygarble_neural.json. Gate: reference.py on
the bundle and the pruned PyTorch model (same CONTRACT.md scoring) make the
same decision on at least bundle.min_agree of the first bundle.gate_rows
validation rows; otherwise exit status 1, no bundle, and both ONNX files
stay in RUN/onnx for inspection. RUN/bundle_gate.json gets the counts.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

from tokenizers import Tokenizer

from . import REPO, data_dir, load_config, run_dir
from .evaluate import read_valid
from .reference import Scorer
from .torchscore import TorchScorer, special_ids


def metadata(cfg, temperature, ids, gate):
    b = cfg["bundle"]
    commit = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    with open(data_dir(cfg, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(run_dir(cfg, "pruned", "prune.json")) as f:
        prune = json.load(f)
    with open(run_dir(cfg, "pruned", "val.json")) as f:
        best = json.load(f)
    shares_path = run_dir(cfg, "shares.json")
    shares = None
    if os.path.exists(shares_path):
        with open(shares_path) as f:
            shares = json.load(f)
    return {
        "format": 1,
        "name": b["name"],
        "version": str(
            b.get("version") or datetime.date.today().strftime("%Y.%m.%d")
        ),
        "labels": ["clean", "gibberish"],
        "max_length": cfg["model"]["max_length"],
        **ids,
        "temperature": temperature,
        "max_chars": b["max_chars"],
        "base_model": cfg["model"]["base"],
        "license": b["license"],
        "git_commit": commit,
        "training": {
            "config": os.path.basename(cfg["_path"]),
            "layers": cfg["model"]["layers"],
            "steps": cfg["train"]["max_steps"],
            "init_from": cfg["model"].get("init_from"),
            "distill": cfg.get("distill"),
            "best_step": best["step"],
            "tokenizer": cfg["model"]["tokenizer"],
            "vocab_kept": prune["kept"],
            "data_rows": manifest["rows"],
            "data_mix": manifest["mix"],
            "real_positives": shares,
            "sources": [
                {
                    "id": s["id"],
                    "licence": s["licence"],
                    "rows": s.get("kept", s.get("rows")),
                    "use": s.get("use", "train"),
                }
                for s in manifest["sources"]
                if not s.get("dropped")
            ],
        },
        "metrics": {
            "validation_f1_first_window": best["val_f1"],
            "prune_agree": prune["check"]["agree"],
            "int8_agree": gate["agree"],
        },
    }


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.bundle")
    ap.add_argument("config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    b = cfg["bundle"]
    pruned, out = run_dir(cfg, "pruned"), run_dir(cfg, "bundle")
    with open(os.path.join(pruned, "temperature.json")) as f:
        temperature = json.load(f)["temperature"]
    tok_path = os.path.join(pruned, "tokenizer.json")
    ids = special_ids(tok_path)

    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shutil.copyfile(
        run_dir(cfg, "onnx", "model.int8.onnx"),
        os.path.join(tmp, "model.onnx"),
    )
    tok = Tokenizer.from_file(tok_path)
    tok.no_truncation()
    tok.no_padding()
    tok.save(os.path.join(tmp, "tokenizer.json"))
    gate = {"rows": 0, "same": 0, "agree": None}
    meta = metadata(cfg, temperature, ids, gate)
    with open(
        os.path.join(tmp, "pygarble_neural.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)

    onnx = Scorer(tmp, threads=1)
    torch_scorer = TorchScorer(
        pruned, temperature, cfg["model"]["max_length"], b["max_chars"]
    )
    rows = read_valid(cfg, b["gate_rows"])
    flips = []
    for r in rows:
        so, st = onnx.score(r["text"]), torch_scorer.score(r["text"])
        same = (so >= 0.5) == (st >= 0.5)
        gate["same"] += same
        if not same:
            flips.append({"text": r["text"][:120], "onnx": so, "torch": st})
    gate["rows"] = len(rows)
    gate["agree"] = gate["same"] / max(1, len(rows))
    gate["min_agree"] = b["min_agree"]
    gate["passed"] = gate["agree"] >= b["min_agree"]
    gate["flips"] = flips[:50]
    with open(run_dir(cfg, "bundle_gate.json"), "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=1, ensure_ascii=False)
    print(
        f"int8 bundle vs PyTorch: {gate['same']}/{gate['rows']} decisions "
        f"equal ({gate['agree']:.3%})",
        flush=True,
    )
    if not gate["passed"]:
        shutil.rmtree(tmp)
        sys.exit(
            f"int8 agreement below {b['min_agree']:.1%}; no bundle "
            f"written; ONNX files kept in {run_dir(cfg, 'onnx')}"
        )
    meta["metrics"]["int8_agree"] = gate["agree"]
    with open(
        os.path.join(tmp, "pygarble_neural.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    if os.path.exists(os.path.join(out, "pygarble_neural.json")):
        shutil.rmtree(out)  # replace an older bundle, never another directory
    os.replace(tmp, out)
    print(f"bundle written to {out}")


if __name__ == "__main__":
    main()
