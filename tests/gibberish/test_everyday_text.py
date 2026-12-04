"""A newcomer's everyday text is clean; real junk is still flagged."""

import pytest

from pygarble import EnsembleDetector

CLEAN = [
    "brb",
    "idk",
    "lgtm",
    "fyi",
    "yaml",
    "npm",
    "jwt",
    "tmrw",
    "thanks, lgtm",
    "hey can u send me the doc tmrw? thx",
    "import numpy as np; arr = np.zeros((3,3))",
    "Hi, I am Bjørn",
    "Straße",
    "encyclopædia",
    "hors d'œuvre",
    "Søren",
    "ok",
    "lol",
    "asap",
    "btw",
]
GARBLED = [
    "asdfghjkl",
    "qwerty",
    "asdf",
    "dfg",
    "zxcv",
    "hjkl",
    "xkqzvbw",
    "jfkdlsa jfkdls",
    "kjhsdfkjh sdfkjh",
    "नमस्ते दुनिया",
    "ðŸ˜‚ðŸ˜‚ so funny",
]


@pytest.mark.parametrize("text", CLEAN)
def test_everyday_text_is_clean(text):
    assert EnsembleDetector().predict(text) is False


@pytest.mark.parametrize("text", GARBLED)
def test_junk_stays_flagged(text):
    assert EnsembleDetector().predict(text) is True
