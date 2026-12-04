"""ONNX export of RUN/pruned and its dynamic int8 quantisation.

  python -m pygarble_training.export CONFIG

RUN/onnx/model.onnx (f32) and RUN/onnx/model.int8.onnx: inputs input_ids
and attention_mask (int64, [batch, seq], both axes dynamic), output logits
(float32, [batch, 2]); opset 17, the TorchScript exporter (dynamo=False),
no token_type_ids input (BERT then uses its all-zero buffer). Quantisation:
onnxruntime quantize_dynamic, QInt8 weights, per channel, reduce_range.
"""

import argparse
import json
import os

import torch

from . import load_config, run_dir

NAMES = ["input_ids", "attention_mask"]


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits


def export(src, out):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        src, attn_implementation="eager", dtype=torch.float32
    ).eval()
    x = torch.tensor([[0, 1000, 2000, 3000, 2]])
    f32 = os.path.join(out, "model.onnx")
    axes = {n: {0: "batch", 1: "seq"} for n in NAMES}
    axes["logits"] = {0: "batch"}
    torch.onnx.export(
        Logits(model),
        (x, torch.ones_like(x)),
        f32,
        input_names=NAMES,
        output_names=["logits"],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    int8 = os.path.join(out, "model.int8.onnx")
    quantize_dynamic(
        f32,
        int8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
    )
    return {"f32": f32, "int8": int8}


def main():
    ap = argparse.ArgumentParser(prog="python -m pygarble_training.export")
    ap.add_argument("config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = run_dir(cfg, "onnx")
    os.makedirs(out, exist_ok=True)
    paths = export(run_dir(cfg, "pruned"), out)
    sizes = {k: os.path.getsize(p) for k, p in paths.items()}
    with open(os.path.join(out, "export.json"), "w") as f:
        json.dump({"bytes": sizes}, f, indent=1)
    print("export", json.dumps(sizes))


if __name__ == "__main__":
    main()
