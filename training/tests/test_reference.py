"""Window logic and score of reference.py, with a fake tokenizer and session
(torch-free, no bundle needed)."""

import numpy as np
from pygarble_training.reference import Scorer, windows


def test_windows():
    assert windows(0, 128) == [0]
    assert windows(126, 128) == [0]
    assert windows(127, 128) == [0, 0, 1]
    assert windows(400, 128) == [0, 137, 274]
    assert windows(400, 128)[-1] + 126 == 400


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False

        class E:
            ids = [10 + (ord(c) % 50) for c in text]

        return E()


class FakeSession:
    def __init__(self):
        self.calls = []

    def run(self, names, feed):
        x = feed["input_ids"]
        assert x.shape[0] == 1 and (feed["attention_mask"] == 1).all()
        self.calls.append(x[0].tolist())
        gib = float(len(x[0]) % 3)  # any deterministic logit
        return [np.array([[0.0, gib]], np.float32)]


def scorer(max_chars=20000):
    s = Scorer.__new__(Scorer)
    s.meta = {
        "max_length": 8,
        "cls_id": 0,
        "sep_id": 2,
        "temperature": 2.0,
        "max_chars": max_chars,
    }
    s.tok, s.session = FakeTok(), FakeSession()
    return s


def test_score_windows_and_temperature():
    s = scorer()
    assert s.score("") == 0.0 and s.session.calls == []
    s.score("abcd")
    assert s.session.calls == [[0] + FakeTok().encode("abcd").ids + [2]]
    s = scorer()
    text = "abcdefghij"  # 10 pieces, windows of 6: starts 0, 2, 4
    got = s.score(text)
    ids = FakeTok().encode(text).ids
    assert s.session.calls == [[0] + ids[a : a + 6] + [2] for a in (0, 2, 4)]
    p = 1 / (1 + np.exp(-(8 % 3) / 2.0))
    assert abs(got - p) < 1e-12
    s = scorer(max_chars=3)
    s.score("abcdefghij")
    assert s.session.calls == [[0] + ids[:3] + [2]]
