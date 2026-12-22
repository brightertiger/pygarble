"""Regression tests of the training-pipeline audit (torch-free)."""

import copy
import gzip
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pygarble_training import (
    bigfit,
    build_data,
    dataset,
)
from pygarble_training import generators as g
from pygarble_training import linear, linear_v3, load_config
from pygarble_training.build_data import key

EN = [
    f"The clerk filed report {i} before the office closed" for i in range(60)
]
RU = [f"Сегодня мы прочитали книгу номер {i} до конца" for i in range(8)]
JA = [f"今日は{i}時に駅で友達に会いました" for i in range(8)]


def _store(path, rows):
    dataset.write_store(
        str(path),
        [
            {"text": t, "role": "prose", "lang": lang, "source": "x"}
            for t, lang in rows
        ],
    )
    return str(path)


def test_v3_mojibake_of_an_english_job_uses_real_rows(tmp_path, monkeypatch):
    rows = [(t, "en") for t in EN] + [(t, "ru") for t in RU]
    rows += [(t, "ja") for t in JA]
    store = dataset.Store(_store(tmp_path / "store", rows))
    plan = {"chunks": 1, "store_per_chunk": 300, "standalone_per_chunk": 0}
    cfg = {"seed": 1, "train": {"p_augment": 0.0}}
    monkeypatch.setattr(
        linear_v3,
        "_W",
        dict(
            cfg=cfg,
            plan=plan,
            shards=[],
            store=store,
            mix=None,
            sa=None,
            excluded=set(),
        ),
    )
    monkeypatch.setattr(g, "GIBBERISH", {"mojibake": (g.mojibake, 1.0)})
    sources, misread = [], g._misread

    def spy(rng, text):
        sources.append(text)
        return misread(rng, text)

    monkeypatch.setattr(g, "_misread", spy)
    out, _redrawn = linear_v3.build_chunk(0)
    english = sum(r[1] == 1 and r[2] == "en" for r in out)
    assert english > 200  # most of the positives drawn are of English jobs
    assert set(sources) <= set(RU + JA) and len(set(sources)) > 9
    assert linear_v3.build_chunk(0)[0] == out


def test_mojibake_never_emits_readable_text():
    ascii_rows = ["email", "Windows 11", "2023"] * 5
    rows = [(t, "ru") for t in ascii_rows]
    rows += [("Обновление Windows 11 для email вышло в 2023 году", "ru")]
    ctx = g.build_context(random.Random(1), rows)
    readable = {w for t, _ in rows for w in t.split()}
    draws = [g.mojibake(random.Random(s), ctx)[0] for s in range(500)]
    assert not any(set(t.split()) <= readable for t in draws)
    assert draws == [g.mojibake(random.Random(s), ctx)[0] for s in range(500)]
    # the last resort always qualifies
    for text in g.FALLBACK_NONLATIN:
        for s in range(200):
            assert g._garbled(*g._misread(random.Random(s), text)), text


def test_build_stops_when_a_held_out_source_fails(tmp_path, monkeypatch):
    def fail(sid, *_args):
        raise RuntimeError(f"source {sid} failed")

    monkeypatch.setattr(build_data, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(build_data, "build_real", fail)
    out = tmp_path / "data"
    cfg = {"seed": 1, "data": {"dir": str(out), "sources": {}}}
    cfg["data"]["real"] = {"pan_wvc10": {}}
    (tmp_path / "c.yaml").write_text(json.dumps(cfg))
    (tmp_path / "bench.csv").write_text("text\nasdf\n")
    argv = ["build_data", str(tmp_path / "c.yaml"), "--exclude-texts"]
    monkeypatch.setattr(sys, "argv", argv + [str(tmp_path / "bench.csv")])
    with pytest.raises(SystemExit, match="pan_wvc10"):
        build_data.main()
    assert out.is_dir() and not (out / "DONE").exists()


def _changed(cfg, path, value):
    cfg = copy.deepcopy(cfg)
    *parents, leaf = path.split(".")
    d = cfg
    for p in parents:
        d = d[p]
    assert d[leaf] != value
    d[leaf] = value
    return cfg


def test_cache_keys_follow_the_settings_that_matter():
    cfg = load_config(linear.resolve("configs/linear.yaml"))

    def paths(c):
        L = c["linear"]
        enc = (max(L["bits"]), L["ngram_min"], L["ngram_max"], L["max_chars"])
        return linear.train_cache(c, None, enc), linear.valid_cache(c, enc)

    train, valid = paths(cfg)
    for path, value, new_valid in (
        ("linear.ngram_max", 4, True),
        ("linear.max_chars", 500, True),
        ("data.dir", "data/other", True),
        ("train.p_augment", 0.1, False),
    ):
        t, v = paths(_changed(cfg, path, value))
        assert t != train and (v != valid) == new_valid, path
    for path, value in (("linear.workers", 3), ("linear.C", 9.0)):
        assert paths(_changed(cfg, path, value)) == (train, valid), path

    plan = {"chunks": 2, "shards": [], "order": [1, 0]}
    chunks = linear_v3.chunk_key(cfg, plan, None, None)
    for path, value, same in (
        ("train.p_augment", 0.1, False),
        ("data.dir", "data/other", False),
        ("linear.ngram_max", 4, True),  # chunks hold texts, not features
    ):
        k = linear_v3.chunk_key(_changed(cfg, path, value), plan, None, None)
        assert (k == chunks) == same, path


class _Model:
    """One feature per word: its length."""

    def encode(self, texts):
        lens = np.array([len(t.split()) for t in texts], np.int32)
        idx = [i for t in texts for i in range(len(t.split()))]
        return lens, np.array(idx, np.int32)

    def count_specs(self):
        return {"all": (lambda idx: idx.astype(np.int64), 32, True)}

    def design(self, v):
        return (lambda idx: idx.astype(np.int64)), 32, (lambda c: c["all"])


def test_bigfit_ignores_a_fit_of_other_settings(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    model, y = _Model(), np.array([0, 1] * 20, np.int8)
    texts = ["a b c d" if k else "a b" for k in y]
    lens, idx = model.encode(texts)
    ip = np.concatenate([[0], np.cumsum(lens)])
    S = (ip, idx, y)
    counts = {"all": np.ones((2, 32), np.int64)}
    counts["all"][1, 2:4] = 20
    monkeypatch.setattr(bigfit, "_G", {})
    G = {"g": (model, S, counts, {"valid": S})}

    def fit(C, fit_key):
        bigfit._G.update(out=str(tmp_path), fit_keys={"v": fit_key})
        return bigfit.fit_logreg(G, [("g", "v", {})], {"C": C}, 1)[0][1]

    first = fit(1.0, "a")
    assert np.array_equal(fit(0.01, "a"), first)  # resumed
    assert not np.array_equal(fit(0.01, "b"), first)  # refitted


def test_bigfit_sample_does_not_depend_on_the_workers():
    class Rows:
        class bench:
            counts = {}

        def chunks(self, job):
            for c in range(3):
                n = 40 + job["id"]
                texts = [
                    "w " * (1 + (job["id"] + c + i) % 9) for i in range(n)
                ]
                yield texts, np.arange(n, dtype=np.int8) % 2, ["en"] * n

    jobs = [
        {"id": k, "a": 0, "b": 100 + k, "source": "s", "lang": "en"}
        for k in range(7)
    ]
    got = [
        bigfit.pass1({"g": _Model}, Rows, jobs, w, 0.3, 5)[0]["g"]
        for w in (1, 3)
    ]
    for a, b in zip(got[0][1], got[1][1]):
        assert len(a) and np.array_equal(a, b)
    assert np.array_equal(got[0][0]["all"], got[1][0]["all"])


def test_bigfit_excludes_what_the_validation_rows_came_from(tmp_path):
    long = "The first sentence is here. The second one follows it."
    _store(tmp_path / "store_valid", [(long, "en")])
    valid = [{"text": "teh first sentnce", "label": 0, "lang": "en"}]
    with open(tmp_path / "valid.jsonl", "w") as f:
        f.write(json.dumps(valid[0]) + "\n")
    cfg = {"data": {"dir": str(tmp_path)}}
    sets = {"valid": valid, "standalone": [{"text": "idk", "label": 0}]}
    keys = bigfit.exclude_keys(cfg, sets)
    for text in (long, "The second one follows it.", valid[0]["text"], "idk"):
        assert key(text) in keys, text


def test_linear_rows_go_through_the_benchmark_filter(tmp_path, monkeypatch):
    path = _store(tmp_path / "store", [(t, "en") for t in EN])
    bench = tmp_path / "exclude_keys.json"
    bench.write_text(json.dumps([key("asdf")]))
    out = iter(["asdf", "qwpo zxmn"] * 50)
    monkeypatch.setattr(linear, "_WORKER", {})
    monkeypatch.setattr(
        dataset, "gibberish", lambda *_a: (next(out), "mash", "und")
    )
    seen, encode = [], linear._encode
    monkeypatch.setattr(
        linear, "_encode", lambda t, *enc: seen.extend(t) or encode(t, *enc)
    )
    enc = (12, 1, 5, 2000)
    linear._pool_task((0, 20, 1, path, None, 0.0, enc, None, str(bench)))
    assert seen.count("qwpo zxmn") == 20 and "asdf" not in seen


def test_shared_tokenizers_and_test_rows_follow_the_settings(
    tmp_path, monkeypatch
):
    tokenizers = pytest.importorskip("tokenizers")
    vocab = [("<unk>", 0.0)] + [(c, -4.0) for c in "abcd"]
    vocab += [(a + b, -2.0) for a in "abcd" for b in "abcd"]
    tok = tokenizers.Tokenizer(tokenizers.models.Unigram(vocab, unk_id=0))
    tok.save(str(tmp_path / "src.json"))
    _store(tmp_path / "store", [(t, "en") for t in EN])
    (tmp_path / "exclude_keys.json").write_text("[]")
    with gzip.open(tmp_path / "s.txt.gz", "wt") as f:
        f.write("\n".join(EN))
    calls = []
    monkeypatch.setattr(bigfit, "tokenizer_rss", lambda _p: {})
    monkeypatch.setattr(
        bigfit,
        "piece_counts",
        lambda *_a: calls.append("prune") or np.ones(len(vocab), np.int64),
    )
    draw = bigfit.test_rows
    monkeypatch.setattr(
        bigfit, "test_rows", lambda *a: calls.append("rows") or draw(*a)
    )
    shard = {"path": str(tmp_path / "s.txt.gz"), "lang": "en", "source": "s"}
    base = {
        "seed": 1,
        "data": {"dir": str(tmp_path)},
        "bigfit": {
            "test_every": 5,
            "test_rows": str(tmp_path / "a" / "heldout_rows.jsonl"),
            "tokenizers": {
                "t": {"path": str(tmp_path / "src.json"), "model_id": "t"}
            },
            "prune": {
                "from": "t",
                "sizes": [10],
                "job_share": 0.5,
                "dir": str(tmp_path / "a"),
            },
        },
    }

    def run(name, cfg):
        calls.clear()
        out = tmp_path / name
        out.mkdir(exist_ok=True)
        cfg = copy.deepcopy(cfg)
        bench = bigfit.BenchmarkFilter(cfg)
        rows = bigfit.ensure_test_rows(cfg, [shard], [], bench, str(out))
        rec = {"plan": {"store_sources_left_out": []}}
        bigfit.prune_step(cfg, rec, None, [shard], str(out), 1)
        path = cfg["bigfit"]["tokenizers"]["t_0k"]["path"]
        for p in (rows, path):
            assert os.path.exists(p)
        return list(calls), {
            os.path.relpath(p, tmp_path)[0] for p in (rows, path)
        }

    assert run("a", base) == (["rows", "prune"], {"a"})
    assert run("b", base) == ([], {"a"})  # another run shares them
    other = _changed(base, "bigfit.prune.job_share", 0.9)
    assert run("c", other)[0] == ["prune"]
    other = _changed(base, "seed", 2)
    assert run("d", other) == (["rows", "prune"], {"d"})
    assert run("d", other) == ([], {"d"})
    assert run("b", base) == ([], {"a"})  # the shared files are untouched
    text = (tmp_path / "src.json").read_text()
    (tmp_path / "src.json").write_text(text.replace("-2.0", "-3.0"))
    assert run("b", base)[0] == ["prune"]
    with gzip.open(tmp_path / "s.txt.gz", "at") as f:
        f.write("\nOne more line")
    assert run("b", base)[0] == ["rows", "prune"]
