"""Write the tiny neural test bundle to tests/fixtures/neural_bundle/.

The bundle follows the neural model contract (model.onnx, tokenizer.json,
pygarble_neural.json) but holds a toy transformer: one layer, hidden size
16, a small Unigram tokenizer, fitted for a few hundred steps so that
keyboard mashing scores high and a plain sentence scores low. It exists only
to test the runtime; it says nothing about real accuracy.

Needs torch, transformers and tokenizers (never CI dependencies):

    python tools/make_neural_fixture.py
"""

import json
import math
import random
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "neural_bundle"
SEED = 20261204
MAX_LENGTH = 128
TEMPERATURE = 1.5
SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]  # XLM-R order: ids 0-3

SENTENCES = [
    "The weather is nice today and we are going for a walk.",
    "Please send me the report before the meeting on Friday.",
    "She bought fresh bread and milk at the corner shop.",
    "We will meet at the station at five in the evening.",
    "The children played in the park until it got dark.",
    "Thank you for your help with the project last week.",
    "Our team finished the work ahead of schedule.",
    "He reads a book every night before going to sleep.",
    "The train was late because of the heavy snow.",
    "Can you call me back when you have a moment?",
    "I think the new restaurant on Main Street is very good.",
    "They are planning a trip to the mountains next summer.",
    "The museum opens at nine and closes at six.",
    "My sister works as a nurse at the city hospital.",
    "Remember to water the plants while I am away.",
    "The price of coffee went up again this month.",
    # Non-Latin input, so the tests exercise non-ASCII text.
    "Сегодня хорошая погода, и мы идём гулять в парк.",
]
LATIN_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
CYRILLIC_ROWS = ["йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"]


def mash(rng: random.Random) -> str:
    rows = CYRILLIC_ROWS if rng.random() < 0.3 else LATIN_ROWS
    words = []
    for _ in range(rng.randint(1, 6)):
        row = rng.choice(rows) if rng.random() < 0.7 else "".join(rows)
        words.append(
            "".join(rng.choice(row) for _ in range(rng.randint(3, 10)))
        )
    return " ".join(words)


def sentence(rng: random.Random) -> str:
    picked = rng.sample(SENTENCES, rng.randint(1, 2))
    return " ".join(picked)


def build_tokenizer():  # type: ignore[no-untyped-def]
    """A SentencePiece-style Unigram tokenizer with a vocabulary counted
    from the fixture sentences. The library's Unigram trainer is not
    reproducible run to run, so the pieces and their scores are computed
    here: whole words weighted by frequency, then single characters."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    counts = Counter(
        "\u2581" + word for text in SENTENCES for word in text.split()
    )
    total = sum(counts.values())
    vocab = [(token, 0.0) for token in SPECIALS]
    vocab += [
        (piece, math.log(count / total))
        for piece, count in sorted(counts.items())
    ]
    chars = sorted(
        set(string.printable.strip())
        | set("".join(CYRILLIC_ROWS))
        | {"\u2581"}
    )
    vocab += [(char, -12.0) for char in chars]
    # Word pieces such as "\u2581и" already cover some prefixed characters.
    seen = {piece for piece, _ in vocab}
    vocab += [
        ("\u2581" + char, -12.5)
        for char in chars
        if char != "\u2581" and "\u2581" + char not in seen
    ]
    assert len({piece for piece, _ in vocab}) == len(vocab)
    tokenizer = Tokenizer(models.Unigram(vocab, unk_id=3))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    for token_id, token in enumerate(SPECIALS):
        assert tokenizer.token_to_id(token) == token_id, token
    return tokenizer


def main() -> None:
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rng = random.Random(SEED)

    tokenizer = build_tokenizer()
    config = BertConfig(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=MAX_LENGTH,
        type_vocab_size=1,
        pad_token_id=1,
        num_labels=2,
    )
    model = BertForSequenceClassification(config)

    def batch(texts, labels):  # type: ignore[no-untyped-def]
        rows = [
            [0]
            + tokenizer.encode(t, add_special_tokens=False).ids[
                : MAX_LENGTH - 2
            ]
            + [2]
            for t in texts
        ]
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), 1, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return ids, mask, torch.tensor(labels)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for step in range(400):
        texts, labels = [], []
        for _ in range(16):
            if rng.random() < 0.5:
                texts.append(mash(rng))
                labels.append(1)
            else:
                texts.append(sentence(rng))
                labels.append(0)
        ids, mask, target = batch(texts, labels)
        loss = model(input_ids=ids, attention_mask=mask, labels=target).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step}: loss {loss.item():.4f}")
    model.eval()

    class Logits(torch.nn.Module):
        def __init__(self, inner):  # type: ignore[no-untyped-def]
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):  # type: ignore
            return self.inner(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits

    OUT.mkdir(parents=True, exist_ok=True)
    ids, mask, _ = batch(["asdf qwer"], [1])
    torch.onnx.export(
        Logits(model),
        (ids, mask),
        str(OUT / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    tokenizer.save(str(OUT / "tokenizer.json"))
    meta = {
        "format": 1,
        "name": "fixture",
        "version": "0",
        "labels": ["clean", "gibberish"],
        "max_length": MAX_LENGTH,
        "cls_id": 0,
        "sep_id": 2,
        "pad_id": 1,
        "temperature": TEMPERATURE,
        "max_chars": 20000,
        "base_model": "none (randomly initialised test fixture)",
        "license": "MIT",
        "git_commit": "",
        "training": {"script": "tools/make_neural_fixture.py", "seed": SEED},
        "metrics": {},
    }
    (OUT / "pygarble_neural.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {OUT} ({total} bytes)")
    if total >= 300_000:
        sys.exit("fixture is over 300 KB")


if __name__ == "__main__":
    main()
