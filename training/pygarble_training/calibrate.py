"""Fit one temperature on the validation logits of RUN/hf_best.

  python -m pygarble_training.calibrate CONFIG

NLL of softmax(logits / T) over the first window of each validation row,
golden-section search over log T; writes RUN/hf_best/temperature.json.
"""

import argparse
import json
import math
import os

import torch

from . import load_config, run_dir
from .dataset import Encoder
from .evaluate import read_valid
from .torchscore import (
    device_of,
    encoder_args,
    first_window_logits,
    load_model,
)


def fit_temperature(logits, labels):
    """T minimising the NLL of softmax(logits / T): golden-section search
    over log T in [log 0.05, log 20]."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels)

    def nll(log_t):
        return float(torch.nn.functional.cross_entropy(z / math.exp(log_t), y))

    a, b = math.log(0.05), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(80):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    t = math.exp((a + b) / 2)
    return t, nll(0.0), nll(math.log(t))


def calibrate(cfg):
    best = run_dir(cfg, "hf_best")
    device = device_of()
    model = load_model(best).to(device)
    encoder = Encoder(*encoder_args(cfg, os.path.join(best, "tokenizer.json")))
    valid = read_valid(cfg)
    logits = first_window_logits(
        model, encoder, [r["text"] for r in valid], device
    )
    temp, before, after = fit_temperature(logits, [r["label"] for r in valid])
    out = {"temperature": temp, "nll_t1": before, "nll": after}
    out["rows"] = len(valid)
    with open(os.path.join(best, "temperature.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("calibration", json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.calibrate")
    ap.add_argument("config")
    calibrate(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
