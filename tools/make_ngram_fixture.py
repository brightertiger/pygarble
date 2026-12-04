"""Write the small ngram_classifier test table to tests/fixtures/ngram_table/.

Standard library only and reproducible. The weights are smoothed log-count
ratios (the NB part of NB-SVM) of hashed character 1- to 5-grams, counted
on a handful of clean sentences and keyboard mashes in Latin and Cyrillic
script, quantised to signed 8-bit integers. It exists to test the runtime;
it says nothing about real accuracy.

    python tools/make_ngram_fixture.py
"""

import hashlib
import json
import math
import random
import unicodedata
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "ngram_table"
SEED = 20261204
BITS = 12
NGRAM_MIN, NGRAM_MAX = 1, 5
MAX_CHARS = 2000

CLEAN = [
    "The weather is nice today and we are going for a walk.",
    "Please send me the report before the meeting on Friday.",
    "She bought fresh bread and milk at the corner shop.",
    "We will meet at the station at five in the evening.",
    "The children played in the park until it got dark.",
    "Thank you for your help with the project last week.",
    "He reads a book every night before going to sleep.",
    "The train was late because of the heavy snow.",
    "Сегодня хорошая погода, и мы идём гулять в парк.",
    "Пожалуйста, пришлите мне отчёт до пятницы.",
    "Дети играли во дворе до самого вечера.",
]
ROWS = [
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
    "йцукенгшщзхъ",
    "фывапролджэ",
    "ячсмитьбю",
]


def mash(rng: random.Random) -> str:
    rows = ROWS[3:] if rng.random() < 0.4 else ROWS[:3]
    return " ".join(
        "".join(rng.choice(rng.choice(rows)) for _ in range(rng.randint(3, 9)))
        for _ in range(rng.randint(1, 5))
    )


def buckets(text: str) -> set:
    """The contract's feature set, written out plainly."""
    t = text[:MAX_CHARS]
    t = unicodedata.normalize("NFKC", t).lower()
    t = "".join("0" if c.isdigit() else c for c in t)
    t = " ".join(t.split())
    if not t:
        return set()
    t = " " + t + " "
    return {
        zlib.crc32(t[i : i + n].encode("utf-8")) & ((1 << BITS) - 1)
        for n in range(NGRAM_MIN, NGRAM_MAX + 1)
        for i in range(len(t) - n + 1)
    }


def main() -> None:
    rng = random.Random(SEED)
    garbled = [mash(rng) for _ in range(60)]
    size = 1 << BITS
    positive = [1.0] * size  # add-one smoothing
    negative = [1.0] * size
    for text in garbled:
        for b in buckets(text):
            positive[b] += 1
    for text in CLEAN:
        for b in buckets(text):
            negative[b] += 1
    p_total, n_total = sum(positive), sum(negative)
    ratios = [
        math.log((positive[b] / p_total) / (negative[b] / n_total))
        for b in range(size)
    ]
    top = max(abs(r) for r in ratios)
    weights = [max(-127, min(127, round(127 * r / top))) for r in ratios]
    raw = bytes(w & 0xFF for w in weights)

    def total(text: str) -> float:
        found = buckets(text)
        return sum(weights[b] for b in found) / math.sqrt(len(found))

    # Put the decision boundary midway between the class means, and make the
    # gap between them span about 8 logits.
    mean_garbled = sum(map(total, garbled)) / len(garbled)
    mean_clean = sum(map(total, CLEAN)) / len(CLEAN)
    scale = round(8.0 / (mean_garbled - mean_clean), 6)
    bias = round(-scale * (mean_garbled + mean_clean) / 2, 6)
    meta = {
        "format": 1,
        "bits": BITS,
        "ngram_min": NGRAM_MIN,
        "ngram_max": NGRAM_MAX,
        "max_chars": MAX_CHARS,
        "scale": scale,
        "bias": bias,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "training": {"script": "tools/make_ngram_fixture.py", "seed": SEED},
        "metrics": {},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ngram_classifier.bin").write_bytes(raw)
    (OUT / "ngram_classifier.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    written = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {OUT} ({written} bytes)")


if __name__ == "__main__":
    main()
