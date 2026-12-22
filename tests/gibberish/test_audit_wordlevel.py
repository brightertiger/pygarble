"""Regressions from the word-level and learned strategy audit."""

import random
import sys
import tracemalloc

import pytest

from pygarble import EnsembleDetector, GarbleDetector, Strategy


def test_word_lookup_knows_contractions():
    detector = GarbleDetector(Strategy.WORD_LOOKUP)
    for text in (
        "I couldn't",
        "I've",
        "It wasn’t",
        "They couldn`t, I´ve heard, and it wasnʼt",
        "We'll say they're late, and she'd agree",
        "You shouldn't've moved the dog’s bowl",
    ):
        assert detector.predict_proba(text) == 0.0, text
    # An ending does not vouch for the word it is attached to.
    assert detector.predict_proba("xkqzv'll wpfjgn't") == 1.0


def test_word_lookup_contraction_of_an_allowlisted_name():
    detector = GarbleDetector(Strategy.WORD_LOOKUP, allowlist=["qxzvk"])
    assert detector.predict_proba("qxzvk'll arrive") == 0.0


def test_short_latin_words_keep_the_word_lookup_vote():
    fusion = EnsembleDetector(profile="english_fusion")
    for text in ("i, j, k", "x_i", "x y z", "Q K V"):
        result = GarbleDetector(Strategy.WORD_LOOKUP).analyze(text)
        assert (result.status, result.score) == ("clean", 0.0), text
        assert fusion.predict(text) is False, text


def test_local_anomaly_abstains_on_allowlisted_compound():
    detector = GarbleDetector(
        Strategy.LOCAL_ANOMALY, allowlist=["qxzjk-wvbnt"]
    )
    assert detector.analyze("qxzjk-wvbnt").status == "insufficient_evidence"


def test_ngram_classifier_does_not_retain_long_words():
    from pygarble.gibberish.strategies.ngram_classifier import Table

    table = Table.bundled()
    rng = random.Random(0)
    # 500 characters, so the per-character digit table stays small.
    texts = [
        "".join(chr(rng.randint(0x4E00, 0x4FF3)) for _ in range(2000))
        for _ in range(10)
    ]
    tracemalloc.start()
    try:
        for text in texts:
            table.score(text)
        retained = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert retained < 1_000_000  # several MB when every word was kept


def test_word_lookup_abstains_without_latin_words():
    text = "йцукен фывапр ячсмить щзхъ"
    result = GarbleDetector(Strategy.WORD_LOOKUP).analyze(text)
    assert result.status == "insufficient_evidence"
    ensemble = EnsembleDetector(
        strategies=[Strategy.NGRAM_CLASSIFIER, Strategy.WORD_LOOKUP],
        voting="majority",
    )
    assert ensemble.predict(text) is True


@pytest.mark.parametrize(
    "strategy", [Strategy.FUNCTION_WORD_DENSITY, Strategy.WORD_COLLOCATION]
)
def test_accents_do_not_inflate_the_word_count(strategy):
    detector = GarbleDetector(strategy)
    accented = (
        "crêperie pâtisserie fiancée brûlée naïveté téléphone hôtelier réseau"
    )
    plain = (
        "creperie patisserie fiancee brulee naivete telephone hotelier reseau"
    )
    assert detector.predict_proba(accented) == detector.predict_proba(plain)
    assert detector.predict(accented) is False


def test_one_letter_words_are_not_unknown():
    detector = GarbleDetector(Strategy.LOCAL_ANOMALY)
    for text in ("The train was late today", "The train was late on a Monday"):
        assert detector.analyze(text).status == "clean", text
    assert detector.analyze("12 34").status == "insufficient_evidence"
    lookup = GarbleDetector(Strategy.WORD_LOOKUP, min_word_length=1)
    assert lookup.predict_proba("I ate a pie") == 0.0


def test_missing_subword_model_is_reported_before_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(FileNotFoundError, match="not bundled"):
        GarbleDetector(Strategy.SUBWORD_CLASSIFIER)
