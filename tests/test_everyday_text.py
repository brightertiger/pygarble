"""A newcomer's everyday text is clean; real junk is still flagged."""

import pytest

from pygarble import EnsembleDetector, Scanner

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


def test_password_with_ampersand_is_found_and_query_pairs_still_end_it():
    scanner = Scanner(categories=["secrets"])
    text = "password=Tr0ub4dor&3xQ"
    found = scanner.scan(text).findings
    assert [text[f.start : f.end] for f in found] == ["Tr0ub4dor&3xQ"]
    url = "https://example.com/login?password=Tr0ub4dorX3xQ&user=bob"
    found = scanner.scan(url).findings
    assert [url[f.start : f.end] for f in found] == ["Tr0ub4dorX3xQ"]
    dsn = "Server=db;Password=Tr0ub4dor&3xQ;Database=prod"
    found = scanner.scan(dsn).findings
    assert [dsn[f.start : f.end] for f in found] == ["Tr0ub4dor&3xQ"]
    flag = "api_key=Xk9mQ2vLp7wZr4&callback"
    found = scanner.scan(flag).findings
    assert [flag[f.start : f.end] for f in found] == ["Xk9mQ2vLp7wZr4"]


def test_surname_in_a_name_is_not_flagged_but_the_insult_is():
    scanner = Scanner(categories=["profanity"])
    assert not scanner.scan("Dick Van Dyke starred in Mary Poppins").flagged
    assert scanner.scan("You are a Dyke.").flagged
    assert scanner.scan("you dyke").flagged
    assert scanner.scan("Stupid Dyke").flagged
