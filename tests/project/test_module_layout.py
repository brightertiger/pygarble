"""Canonical modules and old pointers must share behavior and state."""

import base64
import json
import os
import pickle
import subprocess
import sys
from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

import pygarble
from pygarble import gibberish
from pygarble.gibberish.registry import LEARNED, STRATEGY_MAP, Strategy
from pygarble.gibberish.strategies import _EXPORTS

ROOT = Path(__file__).resolve().parents[2]
_GIBBERISH_MODULES = (
    "analysis",
    "calibration",
    "core",
    "detector",
    "ensemble",
    "options",
    "preprocessing",
    "registry",
    "scoring",
)
_MODULE_PAIRS = [
    ("pygarble." + name, "pygarble.gibberish." + name)
    for name in _GIBBERISH_MODULES
] + [
    (
        "pygarble.strategies." + name,
        "pygarble.gibberish.strategies." + name,
    )
    for name in sorted(set(_EXPORTS.values()))
]


def _run_in_checkout(code):
    # Import this checkout's pygarble, never an installed copy.
    check = (
        "\nimport pathlib, pygarble\n"
        f"root = pathlib.Path({str(ROOT)!r})\n"
        "assert root in pathlib.Path(pygarble.__file__).resolve().parents, "
        "pygarble.__file__\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code + check],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
    )


@pytest.mark.parametrize("canonical_first", [False, True])
def test_old_and_new_modules_are_identical_in_either_import_order(
    canonical_first,
):
    # Fresh processes catch duplicate modules hidden by test collection.
    code = f"""
from importlib import import_module
pairs = {_MODULE_PAIRS!r}
for old, new in pairs:
    first, second = (new, old) if {canonical_first!r} else (old, new)
    a = import_module(first)
    b = import_module(second)
    assert a is b, (old, new)
    parent, _, child = old.rpartition('.')
    assert getattr(import_module(parent), child) is a, old
"""
    result = _run_in_checkout(code)
    assert result.returncode == 0, result.stderr


def test_public_exports_and_strategy_registry_share_classes():
    for name in gibberish.__all__:
        if name != "STRATEGY_MAP":
            assert getattr(pygarble, name) is getattr(gibberish, name)
        assert name in dir(gibberish)
    legacy = import_module("pygarble.strategies")
    canonical = import_module("pygarble.gibberish.strategies")
    for name in canonical.__all__:
        assert getattr(legacy, name) is getattr(canonical, name)
        assert name in dir(legacy)
    old_registry = import_module("pygarble.registry")
    assert old_registry.Strategy is Strategy
    assert old_registry.STRATEGY_MAP is STRATEGY_MAP
    for strategy, cls in STRATEGY_MAP.items():
        if strategy in LEARNED:
            continue  # needs an extra or a model table; own tests
        detector = gibberish.GarbleDetector(strategy)
        assert type(detector._strategy_instance) is cls


def test_pickles_created_before_the_move_still_work():
    # Produced from main at 7a3ff893a26659e7b15763e3d2427a93c6383d39.
    path = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "legacy_layout_pickles.json"
    )
    objects = {
        name: pickle.loads(base64.b64decode(value))
        for name, value in json.loads(path.read_text()).items()
    }
    assert objects["strategy"] is Strategy.VOWEL_RATIO
    assert objects["span"] == gibberish.Span(0, 3, "example")
    for name, current in (
        ("detector", gibberish.GarbleDetector(Strategy.VOWEL_RATIO)),
        ("ensemble", gibberish.EnsembleDetector()),
    ):
        old = objects[name]
        assert type(old) is type(current)
        for text in (
            "Hello world",
            "qxzjkwpv bnmqwer zzxqv",
            "hello\x00world",
        ):
            assert old.predict(text) == current.predict(text)
            assert old.analyze(text) == current.analyze(text)
    for obj in objects.values():
        assert type(pickle.loads(pickle.dumps(obj))) is type(obj)


@pytest.mark.parametrize("module", ["pygarble", "pygarble.gibberish"])
def test_gibberish_exports_keep_strategies_lazy(module):
    code = f"""
import sys
from importlib import import_module
api = import_module({module!r})
assert 'pygarble.gibberish.ensemble' not in sys.modules
assert 'pygarble.gibberish.strategies' not in sys.modules
d = api.GarbleDetector('entropy_based')
assert not d.predict('Hello world')
assert 'pygarble.data.words' not in sys.modules
assert 'pygarble.data.reference' not in sys.modules
assert 'pygarble.data.ngram_ranks' not in sys.modules
assert 'pygarble.data.calibration' not in sys.modules
assert 'pygarble.gibberish.strategies.markov_chain' not in sys.modules
"""
    result = _run_in_checkout(code)
    assert result.returncode == 0, result.stderr


_REMOVED_NAMES = (
    "Finding",
    "ScanReport",
    "Redaction",
    "Scanner",
    "scan",
    "redact",
    "SecretsDetector",
    "PIIDetector",
    "ProfanityDetector",
)


def test_removed_screening_names_point_to_the_last_release_with_them():
    for name in _REMOVED_NAMES:
        with pytest.raises(AttributeError, match="pygarble<0.12"):
            getattr(pygarble, name)
        assert name not in pygarble.__all__
    # PathFinder, not import: a dev install of another checkout would
    # otherwise supply the module.
    for module in ("screening", "scanner", "pii", "secrets", "profanity"):
        assert PathFinder.find_spec(module, pygarble.__path__) is None
