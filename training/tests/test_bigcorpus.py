import gzip
import io
import json
import tarfile

from pygarble_training import bigcorpus
from pygarble_training.build_data import key


def _tarball(path, name, lines):
    data = "".join(f"{i}\t{s}\n" for i, s in enumerate(lines)).encode()
    with tarfile.open(path, "w:gz") as tar:
        for member, body in (("words", b"x\t1\n"), ("sentences", data)):
            info = tarfile.TarInfo(f"{name}/{name}-{member}.txt")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))


def test_build_end_to_end(tmp_path):
    bench = "This exact benchmark sentence must never be kept here."
    real = "A held-out real row that stays out of the corpus."
    news = ["The council met on Monday.", "The council met on Monday."]
    news += [bench, real, "Rates rose again.", "x" * 1500]
    _tarball(tmp_path / "eng_news_1M.tar.gz", "eng_news_1M", news)
    web = ["Rates rose again.", "A web row nobody trained on."]
    _tarball(tmp_path / "eng_web_1M.tar.gz", "eng_web_1M", web)
    (tmp_path / "excl.json").write_text(json.dumps([key(bench)]))
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "r.jsonl").write_text(json.dumps({"text": real}))
    out = tmp_path / "out"
    cfg = {
        "out": str(out),
        "exclude_keys": str(tmp_path / "excl.json"),
        "realcheck_dir": str(tmp_path / "real"),
        "workers": {"before": 2, "after": 2},
        "max_chars": 1000,
        "match_min_chars": 25,
        "match_min_words": 4,
        "max_matches": 5,
        "source_seconds": 60,
        "leipzig_url": f"file://{tmp_path}/{{name}}.tar.gz",
        "licences": {"leipzig": {"licence": "CC-BY-4.0", "page": "p"}},
        "core": ["en"],
        "floors": {"default": 1, "en": 3, "heldout": 1},
        "languages": {
            "en": [
                {"id": "news", "genre": "news", "leipzig": ["eng_news_1M"]},
                {"id": "web", "genre": "web", "heldout": True},
            ]
        },
    }
    cfg["languages"]["en"][1]["leipzig"] = ["eng_web_1M"]
    cfg["licences"]["leipzig"]["url"] = "u"
    (tmp_path / "c.yaml").write_text(json.dumps(cfg))
    bigcorpus.main([str(tmp_path / "c.yaml")])

    with gzip.open(out / "clean" / "en" / "news.txt.gz", "rt") as f:
        rows = f.read().splitlines()
    assert rows[:2] == ["The council met on Monday.", "Rates rose again."]
    assert [len(r) for r in rows[2:]] == [1000, 500]
    with gzip.open(out / "clean" / "en" / "web.txt.gz", "rt") as f:
        assert f.read().splitlines() == ["A web row nobody trained on."]
    m = json.loads((out / "manifest.json").read_text())
    assert m["heldout"] == {"en": "web"}
    assert m["per_lang"]["en"] == {"train_rows": 4, "heldout_rows": 1}
    assert m["exclusion"]["rows_dropped"] == 1
    assert m["exclusion"]["holdout_real_rows_dropped"] == 1
    assert m["below_floor"] == {}
    assert (out / "DONE").exists()


def test_sentences_split_by_script():
    text = "It rained. He left! the end.\n第一句。第二句！"
    assert list(bigcorpus.sentences(text, "en")) == [
        "It rained.",
        "He left! the end.",
        "第一句。第二句！",
    ]
    assert list(bigcorpus.sentences("第一句。第二句！", "zh")) == [
        "第一句。",
        "第二句！",
    ]
