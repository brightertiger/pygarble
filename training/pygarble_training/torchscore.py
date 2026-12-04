"""PyTorch-side helpers shared by train, calibrate, prune and bundle: the
base tokenizer, model loading, first-window logits and TorchScorer (the
CONTRACT.md score computed with a PyTorch model)."""

import os

import numpy as np
import torch

from .reference import windows


def special_ids(tokenizer_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    return {
        k: tok.token_to_id(t)
        for k, t in (
            ("cls_id", "<s>"),
            ("sep_id", "</s>"),
            ("pad_id", "<pad>"),
        )
    }


def base_tokenizer(cfg, path):
    """The base tokenizer.json (no truncation, no padding) at `path`."""
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        os.makedirs(os.path.dirname(path), exist_ok=True)
        src = hf_hub_download(
            cfg["model"]["tokenizer"], "tokenizer.json", token=False
        )
        tok = Tokenizer.from_file(src)
        tok.no_truncation()
        tok.no_padding()
        tok.save(path + ".part")
        os.replace(path + ".part", path)
    return path


def encoder_args(cfg, tokenizer_path):
    s = special_ids(tokenizer_path)
    return (
        tokenizer_path,
        cfg["model"]["max_length"],
        s["cls_id"],
        s["sep_id"],
        s["pad_id"],
    )


def load_model(path):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        path, dtype=torch.float32
    ).eval()


def device_of(cfg=None):
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def first_window_logits(model, encoder, texts, device, batch=256):
    """Logits of the first window of each text (the training crop)."""
    ids = encoder.ids(texts)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = np.zeros((len(ids), 2), np.float32)
    model.eval()
    for a in range(0, len(order), batch):
        idx = order[a : a + batch]
        x, m = encoder.pad_batch([ids[i] for i in idx])
        logits = model(
            input_ids=torch.from_numpy(x).to(device),
            attention_mask=torch.from_numpy(m).to(device),
        ).logits
        out[idx] = logits.float().cpu().numpy()
    return out


class TorchScorer:
    """The CONTRACT.md score computed with a PyTorch model (CPU, one window
    per call), to compare with reference.py on the exported bundle."""

    def __init__(
        self, model_dir, temperature, max_length, max_chars, threads=2
    ):
        from tokenizers import Tokenizer

        torch.set_num_threads(threads)
        self.model = load_model(model_dir)
        self.tok = Tokenizer.from_file(
            os.path.join(model_dir, "tokenizer.json")
        )
        s = special_ids(os.path.join(model_dir, "tokenizer.json"))
        self.cls, self.sep = s["cls_id"], s["sep_id"]
        self.t, self.max_length, self.max_chars = (
            temperature,
            max_length,
            max_chars,
        )

    def encode(self, text):
        return self.tok.encode(
            text[: self.max_chars], add_special_tokens=False
        ).ids

    @torch.no_grad()
    def score(self, text, ids=None):
        ids = self.encode(text) if ids is None else ids
        if not ids:
            return 0.0
        w, ps = self.max_length - 2, []
        for s in windows(len(ids), self.max_length):
            x = torch.tensor([[self.cls] + ids[s : s + w] + [self.sep]])
            z = self.model(input_ids=x, attention_mask=torch.ones_like(x))
            z = z.logits[0].double() / self.t
            ps.append(float(torch.softmax(z, -1)[1]))
        return float(np.mean(ps))
