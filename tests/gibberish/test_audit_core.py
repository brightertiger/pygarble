"""One regression test per audited bug in core, ensemble and calibration."""

import importlib
import string
import threading
import time

import pytest

import pygarble
from pygarble import EnsembleDetector, GarbleDetector, Strategy, calibrate
from pygarble.gibberish.preprocessing import TextFeatures, ascii_alpha_words
from pygarble.gibberish.registry import LEARNED
from pygarble.validation import process_input

LETTERS = string.ascii_lowercase


def test_indic_vowel_signs_stay_inside_the_word():
    tokens = TextFeatures("नमस्ते दुनिया").tokens
    assert [token.text for token in tokens] == ["नमस्ते", "दुनिया"]
    detector = EnsembleDetector(allowlist=["नमस्ते"])
    assert detector.predict("नमस्ते") is False
    # The emoji variation selector is a mark too, but not part of a word.
    assert EnsembleDetector().predict("ℹ️ Please read the notes") is False


def test_accented_words_are_not_split_by_the_ascii_tokenizer():
    assert ascii_alpha_words("La Crêperie déjà vu") == [
        "la",
        "creperie",
        "deja",
        "vu",
    ]


@pytest.mark.parametrize(
    "entry", ["qxzjk-wvbnt", "xkjq_vbnz", "zxqv kjwq", "asdfgh's", "Qxzjkw™"]
)
def test_allowlist_entries_with_separators_match(entry):
    text = f"please review {entry} before friday"
    for strategy in Strategy:
        if strategy not in LEARNED:
            detector = GarbleDetector(strategy, allowlist=[entry])
            assert detector.predict(text) is False, strategy
    assert EnsembleDetector().predict(text) is True
    assert EnsembleDetector(allowlist=[entry]).predict(text) is False


@pytest.mark.parametrize(
    "entry, spelled_out, different",
    [
        ("qxzjk-wvbnt", "QXZJK-WVBNT", "qxzjk? Wvbnt"),
        ("qxzjk-wvbnt", "qxzjk-wvbnt", "qxzjk wvbnt"),
        ("qxzjk99", "qxzjk99", "qxzjk"),
        ("qxzjkwpv-2024", "qxzjkwpv-2024", "qxzjkwpv"),
        ("zxqv kjwq", "zxqv  kjwq", "kjwq zxqv"),
        ("asdfgh's", "asdfgh\u2019s", "asdfgh"),
    ],
)
def test_allowlist_entry_with_separators_matches_only_as_written(
    entry, spelled_out, different
):
    detector = EnsembleDetector(allowlist=[entry])
    scrubbed = TextFeatures(spelled_out, detector.allowlist).scrubbed
    assert not any(char.isalpha() for char in scrubbed)
    assert detector.predict(different) is True


def test_allowlist_lookup_does_not_scale_with_shared_first_words():
    names = [
        f"new {a}{b}{c}" for a in LETTERS for b in LETTERS for c in LETTERS
    ]
    detector = EnsembleDetector(allowlist=names)
    start = time.perf_counter()
    detector.predict("new " * 3000)
    # Walking every entry at every "new" took several seconds.
    assert time.perf_counter() - start < 1


@pytest.mark.parametrize("mark", ["`", "\u00b4", "\u02bc"])
def test_allowlist_treats_every_typed_apostrophe_alike(mark):
    typed = f"asdfgh{mark}s"
    assert EnsembleDetector(allowlist=["asdfgh's"]).predict(typed) is False
    assert EnsembleDetector(allowlist=[typed]).predict("asdfgh's") is False


GARBLED = [
    "qxzjkwpv bnmqwer",
    "asdfghjkl",
    "please review xkjqzv now",
    "zzkqxv wqpt",
    "the wvbntq report",
]
CLEAN = [
    "hello world",
    "please send the invoice",
    "the meeting moved to friday",
    "Kubernetes pods restarted",
    "12345",
]


@pytest.mark.parametrize(
    "voting", ["majority", "any", "all", "average", "weighted", "fisher"]
)
def test_calibrated_threshold_reproduces_the_reported_metrics(voting):
    members = [
        Strategy.MARKOV_CHAIN,
        Strategy.WORD_LOOKUP,
        Strategy.LOG_LIKELIHOOD_RATIO,
        Strategy.KEYBOARD_ADJACENCY,
    ]
    options = {"strategies": members, "voting": voting}
    if voting == "weighted":
        options["weights"] = [1.0, 2.0, 0.5, 0.0]
    report = calibrate(EnsembleDetector(**options), GARBLED, CLEAN)
    for point in (report.recommended, *report.points):
        rebuilt = EnsembleDetector(threshold=point.threshold, **options)
        recall = sum(rebuilt.predict(GARBLED)) / len(GARBLED)
        fpr = sum(rebuilt.predict(CLEAN)) / len(CLEAN)
        assert (recall, fpr) == (point.recall, point.false_positive_rate)


def test_calibrate_rejects_bare_strings():
    with pytest.raises(TypeError, match="garbled must be an iterable"):
        calibrate(EnsembleDetector(), "qxzjkwpv", ["hello"])
    with pytest.raises(TypeError, match="clean must be an iterable"):
        calibrate(EnsembleDetector(), ["qxzjkwpv"], "hello")


def test_unknown_strategy_names_get_the_same_message_everywhere():
    for build in (
        lambda: GarbleDetector("nope"),
        lambda: EnsembleDetector(["nope"]),
        lambda: EnsembleDetector(strategy_kwargs={"nope": {}}),
    ):
        with pytest.raises(ValueError, match="unknown strategy: nope; choose"):
            build()


def test_timeout_returns_without_waiting_for_running_work():
    release = threading.Event()
    start = time.perf_counter()
    try:
        # The builtin, also on Python 3.10.
        with pytest.raises(TimeoutError, match="timeout_per_text"):
            process_input(
                ["text"] * 10, lambda _: release.wait(5), 2, timeout=0.1
            )
        assert time.perf_counter() - start < 2
    finally:
        release.set()


def test_lazy_export_import_errors_are_not_hidden(monkeypatch):
    def broken(*args):
        raise ImportError("No module named 'missing_dependency'")

    monkeypatch.delitem(vars(pygarble), "calibrate", raising=False)
    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.raises(ImportError, match="missing_dependency"):
        pygarble.calibrate
    with pytest.raises(AttributeError):
        pygarble.no_such_name


@pytest.mark.parametrize("voting", ["average", "majority", "weighted"])
def test_mean_of_equal_scores_is_that_score(voting):
    member = GarbleDetector(Strategy.MARKOV_CHAIN).score("qxzjkwpv")
    ensemble = EnsembleDetector(
        [Strategy.MARKOV_CHAIN] * 3,
        voting=voting,
        weights=[0.1, 0.7, 0.3] if voting == "weighted" else None,
    )
    assert ensemble.score("qxzjkwpv") == member
