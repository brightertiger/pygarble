"""Type checkers must see a scalar for one text and a list for a batch."""

from pathlib import Path

import pytest

USE = """
from typing import List

from pygarble import EnsembleDetector, GarbleDetector

single = GarbleDetector("markov_chain")
several = EnsembleDetector()
a: bool = single.analyze("x").garbled or several.predict("x")
b: bool = single.score("x") > 0.5 and several.score("x") > 0.5
c: List[bool] = [r.garbled for r in several.analyze(["x"])]
d: float = sum(single.predict_proba(["x"])) + sum(several.score(["x"]))
"""


def test_results_are_typed_by_input(tmp_path, monkeypatch):
    api = pytest.importorskip("mypy.api")
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    out, err, code = api.run(["--cache-dir", str(tmp_path), "-c", USE])
    assert code == 0, out + err
