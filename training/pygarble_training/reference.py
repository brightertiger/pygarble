"""The scorer of CONTRACT.md on a bundle directory: onnxruntime, tokenizers
and numpy only. The package runtime must agree with it to 1e-5.

  python -m pygarble_training.reference BUNDLE "some text" ...
"""

import json
import os
import sys

import numpy as np


def windows(n, max_length):
    """Start offsets of the windows over n pieces."""
    w = max_length - 2
    if n <= w:
        return [0]
    return [0, (n - w) // 2, n - w]


class Scorer:
    def __init__(self, bundle, threads=1):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        with open(os.path.join(bundle, "pygarble_neural.json"), "rb") as f:
            self.meta = json.loads(f.read().decode("utf-8"))
        if self.meta.get("format") != 1:
            raise ValueError(
                f"unsupported bundle format {self.meta['format']}"
            )
        self.tok = Tokenizer.from_file(os.path.join(bundle, "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.session = ort.InferenceSession(
            os.path.join(bundle, "model.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def score(self, text):
        m = self.meta
        ids = self.tok.encode(text[: m["max_chars"]], add_special_tokens=False)
        ids = ids.ids
        if not ids:
            return 0.0
        w, ps = m["max_length"] - 2, []
        for s in windows(len(ids), m["max_length"]):
            x = np.array(
                [[m["cls_id"]] + ids[s : s + w] + [m["sep_id"]]],
                dtype=np.int64,
            )
            feed = {"input_ids": x, "attention_mask": np.ones_like(x)}
            z = self.session.run(["logits"], feed)[0][0].astype(np.float64)
            z = np.exp((z - z.max()) / m["temperature"])
            ps.append(z[1] / z.sum())
        return float(np.mean(ps))


if __name__ == "__main__":
    scorer = Scorer(sys.argv[1])
    for t in sys.argv[2:]:
        print(f"{scorer.score(t):.6f}\t{t}")
