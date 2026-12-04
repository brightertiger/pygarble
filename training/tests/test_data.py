"""Benchmark exclusion in build_data and the --benchmark-dir report of
evaluate, on the three-row fake benchmark directory (torch-free)."""

import os

from pygarble_training import build_data, evaluate

FAKE = os.path.join(os.path.dirname(__file__), "fixtures", "benchmark")


def files():
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(FAKE) for f in fs)


def test_exclusion_reads_every_benchmark_row():
    keys = build_data.exclusion_keys(files())
    assert build_data.key("  QZXV kjwp\tfhgt ") in keys  # A, normalised
    assert build_data.key("Fake clean row for the PIPELINE test") in keys
    assert build_data.key("xkcd qwpz vbnm lkjh") in keys
    assert build_data.key("Una frase limpia en ESPAÑOL") in keys
    assert build_data.key("a different clean row") not in keys


def test_benchmark_report_on_fake_dir():
    rep = evaluate.benchmark_report(FAKE, lambda t: 0.9 if "q" in t else 0.1)
    assert rep["A"] == {"rows": 1, "capture": 1.0}
    b = rep["B"]
    assert b["rows"] == 3 and b["positives"] == 1
    assert b["precision"] == 1.0 and b["recall"] == 1.0 and b["fpr"] == 0.0
    by = rep["B_by_language"]
    assert set(by) == {"en", "es"}
    assert by["es"]["rows"] == 1 and by["es"]["fpr"] == 0.0
