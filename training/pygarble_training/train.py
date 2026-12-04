"""Train the classifier with the Lightning Trainer, driven by the config.

  python -m pygarble_training.train CONFIG [--init-from HF_DIR]
         [--resume last|CKPT] [--set key=value ...]

The model starts from `model.init_from` (or --init-from) when given, else
from `model.base`, keeping its first `model.layers` layers; with
`distill.teacher` a frozen teacher's soft labels are mixed into the loss.
Outputs under RUN = runs/<name>: ckpt/ (last.ckpt and the best on val_f1),
logs/ (CSV), hf/ (final model + tokenizer.json), hf_best/ (the best
checkpoint's model + tokenizer.json + val.json), shares.json (the real and
generated shares of positives seen) and, at the end, train.done.
`--resume last` continues from ckpt/last.ckpt when it exists.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from . import REPO, data_dir, load_config, resolve, run_dir
from .dataset import Encoder, batch_stream, real_mix
from .evaluate import read_valid
from .model import Classifier
from .standalone import ensure_tables
from .torchscore import base_tokenizer, encoder_args


def valid_batches(cfg, encoder, batch=256):
    rows = read_valid(cfg)
    ids = encoder.ids(r["text"] for r in rows)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = []
    for a in range(0, len(order), batch):
        idx = order[a : a + batch]
        x, m = encoder.pad_batch([ids[i] for i in idx])
        y = np.array([rows[i]["label"] for i in idx], np.int64)
        out.append(
            {
                "input_ids": torch.from_numpy(x),
                "attention_mask": torch.from_numpy(m),
                "labels": torch.from_numpy(y),
            }
        )
    return out


class Progress(Callback):
    """Plain progress lines for run.log: loss, lr and steps per second."""

    def __init__(self, every):
        self.every, self.t0, self.s0 = every, None, 0

    def on_train_batch_end(self, trainer, module, outputs, batch, i):
        step = trainer.global_step
        if self.t0 is None:
            self.t0, self.s0 = time.time(), step
            return
        if step % self.every == 0:
            rate = (step - self.s0) / max(1e-9, time.time() - self.t0)
            loss = float(outputs["loss"]) if outputs else float("nan")
            lr = trainer.optimizers[0].param_groups[0]["lr"]
            print(
                f"step {step} loss {loss:.4f} lr {lr:.2e} {rate:.2f} it/s",
                flush=True,
            )

    def on_validation_end(self, trainer, module):
        m = {
            k: round(float(v), 5)
            for k, v in trainer.callback_metrics.items()
            if k.startswith("val_")
        }
        if trainer.sanity_checking:
            return
        print(f"eval step {trainer.global_step} {json.dumps(m)}", flush=True)


def save_hf(module, out, tok_path, info, extra=None):
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    module.model.save_pretrained(tmp)
    shutil.copy(tok_path, os.path.join(tmp, "tokenizer.json"))
    with open(os.path.join(tmp, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    if extra:
        with open(os.path.join(tmp, "val.json"), "w") as f:
            json.dump(extra, f, indent=1)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.train")
    ap.add_argument("config")
    ap.add_argument("--init-from", help="saved HF directory to start from")
    ap.add_argument("--resume", help="'last' or a checkpoint path")
    ap.add_argument("--set", nargs="*", default=[], help="key=value")
    a = ap.parse_args()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = load_config(a.config, a.set)
    t, mc = cfg["train"], cfg["model"]
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    commit = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    init = a.init_from or mc.get("init_from")
    init = resolve(init) if init else None
    dist = dict(cfg.get("distill") or {})
    if dist.get("teacher"):
        dist["teacher"] = resolve(dist["teacher"])
    info = {"commit": commit or None, "config": cfg, "init_from": init}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    torch.set_float32_matmul_precision("high")
    L.seed_everything(cfg["seed"], workers=True)

    tok_path = base_tokenizer(cfg, run_dir(cfg, "base_tokenizer.json"))
    enc_args = encoder_args(cfg, tok_path)

    ckpt_path, start_step = None, 0
    if a.resume:
        p = os.path.join(out, "ckpt", "last.ckpt")
        p = p if a.resume == "last" else a.resume
        if os.path.exists(p):
            ckpt_path = p
            start_step = torch.load(p, map_location="cpu", weights_only=False)[
                "global_step"
            ]
            print(f"resuming from {p} at step {start_step}", flush=True)
        else:
            print(f"no checkpoint at {p}; starting fresh", flush=True)

    shares, mix = real_mix(
        data_dir(cfg, "positives"),
        t.get("real") or {},
        t["max_steps"],
        t["batch"],
    )
    with open(os.path.join(out, "shares.json"), "w") as f:
        json.dump(shares, f, indent=1)
    print("positives seen:", json.dumps(shares), flush=True)

    standalone = ensure_tables(cfg)
    print("standalone frequent-token rows:", standalone, flush=True)
    workers = t.get("workers", 8)
    # Generated rows matching a benchmark text are redrawn; workers count.
    redraws = mp.Value("q", 0)
    train_dl = DataLoader(
        batch_stream(
            data_dir(cfg, "store"),
            enc_args,
            t["batch"],
            cfg["seed"],
            start_step,
            t.get("pool_batches", 16),
            t["p_augment"],
            mix,
            standalone,
            data_dir(cfg, "exclude_keys.json"),
            redraws,
        ),
        batch_size=None,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
    val = DataLoader(valid_batches(cfg, Encoder(*enc_args)), batch_size=None)

    module = Classifier(
        init or mc["base"],
        lr=float(t["lr"]),
        weight_decay=t.get("weight_decay", 0.01),
        warmup_steps=t.get("warmup_steps", 1000),
        total_steps=t["max_steps"],
        teacher=dist.get("teacher"),
        alpha=dist.get("alpha", 0.5),
        temperature=dist.get("temperature", 2.0),
        layers=mc.get("layers"),
        pad_id=enc_args[4],
    )
    best = ModelCheckpoint(
        dirpath=os.path.join(out, "ckpt"),
        monitor="val_f1",
        mode="max",
        save_top_k=1,
        save_last=True,
        filename="best-{step}-{val_f1:.4f}",
    )
    gpu = torch.cuda.is_available()
    trainer = L.Trainer(
        accelerator="auto",
        devices=1,
        precision=t.get("precision", "bf16-mixed") if gpu else "32-true",
        max_steps=t["max_steps"],
        val_check_interval=t.get("val_check_interval", 2000),
        check_val_every_n_epoch=None,
        log_every_n_steps=t.get("log_every", 50),
        gradient_clip_val=t.get("grad_clip", 1.0),
        enable_progress_bar=False,
        logger=CSVLogger(out, name="logs"),
        callbacks=[best, Progress(t.get("log_every", 50))],
    )
    t0 = time.time()
    trainer.fit(module, train_dl, val, ckpt_path=ckpt_path)
    save_hf(module, os.path.join(out, "hf"), tok_path, info)
    if best.best_model_path:
        sd = torch.load(
            best.best_model_path, map_location="cpu", weights_only=False
        )
        module.load_state_dict(sd["state_dict"], strict=False)
        best_step = sd["global_step"]
    else:
        best_step = trainer.global_step
    m = trainer.validate(module, val, verbose=False)[0]
    val_rep = {k: float(v) for k, v in m.items()}
    val_rep.update(step=best_step, layers=mc.get("layers"), name=cfg["name"])
    save_hf(module, os.path.join(out, "hf_best"), tok_path, info, val_rep)
    info["benchmark_redraws"] = redraws.value
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    done = {
        "steps": trainer.global_step,
        "benchmark_redraws": redraws.value,
        "best": val_rep,
        "seconds": round(time.time() - t0),
        "best_ckpt": best.best_model_path,
    }
    with open(os.path.join(out, "train.done"), "w") as f:
        json.dump(done, f, indent=1)
    print("training done:", json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
