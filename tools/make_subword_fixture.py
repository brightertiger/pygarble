"""Write the subword_classifier test model to tests/fixtures/subword_model/.

Needs only the tokenizers package; reproducible. The tokenizer is a tiny
SentencePiece-style Unigram whose pieces are counted from a handful of
English, Russian and Chinese sentences (the library's Unigram trainer is not
reproducible run to run). The weights are smoothed log-count ratios of the
contract's features (piece ids, hashed adjacent pairs, shape bins) between
those sentences and generated keyboard mashes and random CJK strings,
quantised to signed 8-bit. It exists to test the runtime; it says nothing
about real accuracy.

    python tools/make_subword_fixture.py
"""

import bisect
import hashlib
import json
import math
import random
import struct
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "subword_model"
SEED = 20261204
PAIR_BITS = 8
MAX_CHARS = 2000
EDGES_PIECES = [0.2, 0.35, 0.5]
EDGES_SINGLE = [0.25, 0.5, 0.75]
SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]
MARK = "▁"

CLEAN = [
    "The weather is nice today and we are going for a walk.",
    "Please send me the report before the meeting on Friday.",
    "She bought fresh bread and milk at the corner shop.",
    "The children played in the park until it got dark.",
    "Thank you for your help with the project last week.",
    "Сегодня хорошая погода, и мы идём гулять в парк.",
    "Пожалуйста, пришлите мне отчёт до пятницы.",
    "Дети играли во дворе до самого вечера.",
    "今天天气很好，我们去公园散步。",
    "请在星期五开会之前把报告发给我。",
    "孩子们在公园里一直玩到天黑。",
]
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "йцукенгшщзхъ", "фывапролджэ"]
HAN = (
    "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年"
    "得就那要下以生会自着去之过家学对可她里后小么心多天而能好都然"
    "没日于起还发成事只作当想看文无开手十用主行方又如前所本见经头"
    "面公同三已老从动两长知民样现分将外但身些与高意进把法此实回二"
    "理美点月明其种声全工己话儿者向情部正名定女问力机给等几很业最"
    "间新什打便位因重被走电四第门相次东政海口使教西再平真听世气信"
    "北少关并内加化由却代军产入先山五太水万市眼体别处总才场师书比"
    "住员九笑性通目华报立马命张活难神数件安表原车白应路期叫死常提"
    "感金何更反合放做系计或司利受光王果亲界及今京务制解各任至清物"
    "台象记边共风战干接它许八特觉望直服毛林题建南度统色字请交爱让"
    "认算论百吃义科怎元社术结六功指思非流每青管夫连远资队跟带花快"
    "条院变联言权往展该领传近留红治决周保达办运武半候七必城父强步"
    "完革深区即求品士转量空甚众技轻程告江语英基派满式李息写呢识极"
    "令黄德收脸钱党倒未持取设始版双历越史商千片容研像找友孩站广改"
    "议形委早房音火际则首单据导影失拿网香似斯专石若兵弟谁校读志飞"
    "观争究包组造落视济喜离虽坐集编宝谈府拉黑且随格尽剑讲布杀微怕"
    "母调局根曾准团段终乐切级克精哪官示冷域"
)


def build_tokenizer():  # type: ignore[no-untyped-def]
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    words = Counter(
        MARK + word
        for text in CLEAN
        for word in text.split()
        if not any("一" <= c <= "鿿" for c in word)
    )
    han = Counter(c for text in CLEAN for c in text if "一" <= c <= "鿿")
    total = sum(words.values()) + sum(han.values())
    vocab = [(token, 0.0) for token in SPECIALS]
    vocab += [(p, math.log(n / total)) for p, n in sorted(words.items())]
    vocab += [(c, math.log(n / total)) for c, n in sorted(han.items())]
    chars = sorted(
        set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        | set(".,!?;:'\"-()，。")
        | set("".join(ROWS))
        | set("".join(CLEAN[5:8]).lower())
        | set(HAN)
    )
    seen = {piece for piece, _ in vocab}
    vocab += [(c, -12.0) for c in chars if c not in seen and not c.isspace()]
    seen = {piece for piece, _ in vocab}
    vocab += [(MARK, -11.0)] if MARK not in seen else []
    vocab += [
        (MARK + c, -12.5)
        for c in chars
        if not c.isspace() and MARK + c not in seen
    ]
    assert len({p for p, _ in vocab}) == len(vocab)
    tokenizer = Tokenizer(models.Unigram(vocab, unk_id=3))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    return tokenizer, vocab


def junk(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return "".join(rng.choice(HAN) for _ in range(rng.randint(6, 20)))
    rows = ROWS[3:] if rng.random() < 0.4 else ROWS[:3]
    return " ".join(
        "".join(rng.choice(rng.choice(rows)) for _ in range(rng.randint(3, 9)))
        for _ in range(rng.randint(1, 5))
    )


def features(tokenizer, single, vocab_size, text):  # type: ignore
    """The contract's feature set, written out plainly."""
    text = text[:MAX_CHARS]
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    found = set(ids)
    found |= {
        vocab_size
        + (zlib.crc32(struct.pack("<II", a, b)) & (2**PAIR_BITS - 1))
        for a, b in zip(ids, ids[1:])
    }
    s0 = vocab_size + 2**PAIR_BITS
    q1 = len(ids) / max(1, len(text.strip()))
    q2 = sum(single[i] for i in ids) / len(ids)
    found |= {
        s0 + bisect.bisect_right(EDGES_PIECES, q1),
        s0 + len(EDGES_PIECES) + 1 + bisect.bisect_right(EDGES_SINGLE, q2),
    }
    return found


def main() -> None:
    rng = random.Random(SEED)
    tokenizer, vocab = build_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    single = [
        1 if p not in SPECIALS and len(p.lstrip(MARK) or p) == 1 else 0
        for p, _ in vocab
    ]
    size = (
        vocab_size + 2**PAIR_BITS + len(EDGES_PIECES) + len(EDGES_SINGLE) + 2
    )
    garbled = [junk(rng) for _ in range(80)]
    positive, negative = [1.0] * size, [1.0] * size
    for texts, counts in ((garbled, positive), (CLEAN, negative)):
        for text in texts:
            for f in features(tokenizer, single, vocab_size, text):
                counts[f] += 1
    p_total, n_total = sum(positive), sum(negative)
    ratios = [
        math.log((positive[f] / p_total) / (negative[f] / n_total))
        for f in range(size)
    ]
    top = max(abs(r) for r in ratios)
    weights = [max(-127, min(127, round(127 * r / top))) for r in ratios]

    def total(text: str) -> float:
        found = features(tokenizer, single, vocab_size, text)
        return sum(weights[f] for f in found) / math.sqrt(len(found))

    mean_garbled = sum(map(total, garbled)) / len(garbled)
    mean_clean = sum(map(total, CLEAN)) / len(CLEAN)
    scale = round(8.0 / (mean_garbled - mean_clean), 6)
    bias = round(-scale * (mean_garbled + mean_clean) / 2, 6)

    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUT / "tokenizer.json"))
    raw = bytes(w & 0xFF for w in weights) + bytes(single)
    (OUT / "subword_classifier.bin").write_bytes(raw)
    meta = {
        "format": 1,
        "vocab_size": vocab_size,
        "pair_bits": PAIR_BITS,
        "shape": True,
        "edges_pieces_per_char": EDGES_PIECES,
        "edges_single_share": EDGES_SINGLE,
        "max_chars": MAX_CHARS,
        "scale": scale,
        "bias": bias,
        "sha256": {
            name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
            for name in ("tokenizer.json", "subword_classifier.bin")
        },
        "tokenizer_source": {
            "model": "test fixture (tools/make_subword_fixture.py)",
            "revision": None,
            "license": "MIT",
        },
        "training": {"script": "tools/make_subword_fixture.py", "seed": SEED},
        "metrics": {},
    }
    (OUT / "subword_classifier.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {OUT} ({written} bytes)")


if __name__ == "__main__":
    main()
