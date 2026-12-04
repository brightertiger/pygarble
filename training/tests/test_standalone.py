"""Standalone frequent-token rows (torch-free)."""

import random
import re

from pygarble_training import dataset
from pygarble_training.standalone import Standalone, build_tables

ROWS = (
    [("ok thanks, see you soon!", "en")] * 6
    + [("Thanks for the update, see you at NASA and FYI the ESA.", "en")] * 5
    + [("ありがとう。今日はいい天気ですね。", "ja")] * 4
    + [("kya kar rahe ho yaar", "hi-Latn")] * 3
    + [("Привет, как дела?", "ru")] * 3
)


def test_tables_and_rows_are_deterministic(tmp_path):
    dataset.write_store(
        str(tmp_path / "store"),
        (
            {"text": t, "role": "short", "lang": lang, "source": "x"}
            for t, lang in ROWS
        ),
    )
    kw = dict(
        workers=1, top=6, valid=2, caps_min=3, caps_valid_min=1, min_table=1
    )
    a = build_tables(str(tmp_path / "store"), str(tmp_path / "a.json"), **kw)
    b = build_tables(str(tmp_path / "store"), str(tmp_path / "b.json"), **kw)
    assert a == b
    assert "ok" in a["langs"]["en"]["train"] + a["langs"]["en"]["valid"]
    assert "ありがとう" in a["langs"]["ja"]["train"]
    assert set(a["caps"]["train"]) == {"NASA", "FYI", "ESA"}
    assert "hi-Latn" in a["langs"] and "ru" in a["langs"]

    sa = Standalone(str(tmp_path / "a.json"), p=0.1)
    draws = [sa.draw(random.Random(f"s{i}")) for i in range(400)]
    assert draws == [sa.draw(random.Random(f"s{i}")) for i in range(400)]
    kinds = {tag for _t, tag, _l in draws}
    assert kinds == {
        "standalone:" + k
        for k in ("single", "sequence", "caps", "caps_sequence", "elongated")
    }
    caps = set(a["caps"]["train"])
    for text, tag, lang in draws:
        if tag == "standalone:single" and lang != "ja":
            assert " " not in text
        if tag == "standalone:caps_sequence":
            toks = re.split(r",? |/ ", text.replace(" / ", " "))
            assert 2 <= len(toks) <= 5 and set(toks) <= caps
    assert any(
        re.search(r"(\w)\1\1", t)
        for t, tag, _l in draws
        if tag == "standalone:elongated"
    )
