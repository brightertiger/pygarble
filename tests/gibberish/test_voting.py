"""Fisher voting: tail p-values, their combination and english_fusion."""

import copy
import itertools
import math
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from pygarble import EnsembleDetector, Strategy
from pygarble.data import SCORE_NULL_TAILS, TAIL_GRID
from pygarble.ensemble import PROFILES
from pygarble.gibberish.analysis import Evidence
from pygarble.gibberish.fisher import (
    combined_p_value,
    fisher_score,
    tail_p_value,
)
from pygarble.gibberish.measures import Lcg
from pygarble.gibberish.registry import LEARNED

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FUSION = [
    Strategy.WORD_LOOKUP,
    Strategy.LOG_LIKELIHOOD_RATIO,
    Strategy.CROSS_PARSING,
]
ENGLISH = [
    "The committee will meet again next week.",
    "Please send the signed contract to our office before Friday.",
    (
        "The weather has been unusually warm this autumn, and many "
        "gardeners are still harvesting tomatoes and beans from their "
        "plots while the evenings slowly grow shorter."
    ),
    (
        "Sure. To rotate the logs, set the handler to RotatingFileHandler "
        "with a maximum size of ten megabytes and keep five backups. "
        "Restart the service afterwards and confirm that the new file is "
        "being written. If nothing appears, check the permissions first."
    ),
]
INVENTED = (
    "glorb biga nuba sinja dabba horp minbo samboz sillinth manj hoopi "
    "alganth morphobon nila napt"
)
MASH = "asdkfj qwpoeiru zxmcnv lkjasdf poiuqwer mnbvzx qwerlkj asdfpoiu"


def test_tail_p_value_walks_the_grid():
    assert tail_p_value(0.05, THRESHOLDS, TAIL_GRID) == 1.0
    assert tail_p_value(0.15, THRESHOLDS, TAIL_GRID) == 0.5
    assert tail_p_value(0.45, THRESHOLDS, TAIL_GRID) == 0.05
    assert tail_p_value(0.95, THRESHOLDS, TAIL_GRID) == 0.001


def test_tail_p_value_is_strict_at_a_threshold():
    assert tail_p_value(0.1, THRESHOLDS, TAIL_GRID) == 1.0
    assert tail_p_value(0.4, THRESHOLDS, TAIL_GRID) == 0.1
    # A mass point at zero never counts as extreme.
    assert tail_p_value(0.0, (0.0,) * 9, TAIL_GRID) == 1.0


def test_tail_p_value_stops_at_first_failure():
    assert tail_p_value(0.5, (0.1, 0.9, 0.2), TAIL_GRID) == 0.5


def test_empty_tail_table_gives_one():
    assert tail_p_value(1.0, (), TAIL_GRID) == 1.0


def test_single_member_at_alpha_scores_one_half():
    p = combined_p_value([0.001])
    assert p == 0.001
    assert fisher_score(p, 0.001) == 0.5


def test_two_members_match_the_hand_computed_value():
    x = -2 * 2 * math.log(0.01)
    assert x == pytest.approx(18.420680743952367)
    expected = 0.0001 * (1 + 9.210340371976184)
    assert combined_p_value([0.01, 0.01]) == pytest.approx(expected)
    assert combined_p_value([0.01, 0.01]) == pytest.approx(0.00102103404)


def test_three_members_use_the_full_series():
    half = -3 * math.log(0.1)
    expected = 0.001 * (1 + half + half**2 / 2)
    assert combined_p_value([0.1, 0.1, 0.1]) == pytest.approx(expected)


def test_quiet_members_score_zero():
    assert combined_p_value([1.0, 1.0, 1.0]) == 1.0
    assert fisher_score(1.0, 0.001) == 0.0


def test_combined_p_value_is_capped_at_one():
    assert combined_p_value([1.0] * 32) <= 1.0


def _direct_series(p_values):
    # The combination as first shipped, kept to pin the fast path.
    half = -sum(math.log(p) for p in p_values)
    term = total = 1.0
    for j in range(1, len(p_values)):
        term *= half / j
        total += term
    return min(1.0, math.prod(p_values) * total)


def test_combined_p_value_matches_the_direct_series_bit_for_bit():
    grid = (1.0,) + TAIL_GRID
    lcg = Lcg(20260929)
    checked = 0
    for k in range(1, 33):
        for _ in range(3000):
            p_values = [grid[lcg.below(len(grid))] for _ in range(k)]
            assert combined_p_value(p_values) == _direct_series(p_values)
            checked += 1
    for k in (1, 2, 3):
        for p_values in itertools.product(grid, repeat=k):
            assert combined_p_value(p_values) == _direct_series(p_values)
            checked += 1
    assert checked == 97110


@pytest.mark.parametrize("k", [244, 500, 1000, 2000])
def test_combined_p_value_survives_many_extreme_members(k):
    p = combined_p_value([0.001] * k)
    assert not math.isnan(p)
    assert math.isfinite(p)
    assert 0.0 <= p < 1e-300
    assert fisher_score(p, 0.001) == 1.0


def test_combined_p_value_survives_an_underflowing_product():
    # 0.001 ** 110 underflows while the series stays finite.
    p = combined_p_value([0.001] * 110)
    half = 110 * math.log(1000)
    log_terms = [j * math.log(half) - math.lgamma(j + 1) for j in range(110)]
    peak = max(log_terms)
    log_sum = peak + math.log(sum(math.exp(t - peak) for t in log_terms))
    assert p == pytest.approx(math.exp(log_sum - half), rel=1e-9)
    assert 1e-193 < p < 1e-192


def test_combined_p_value_stays_near_one_for_many_quiet_members():
    # 0.5 ** 1100 underflows and the series overflows; the chi-square
    # survival at 2200 degrees of freedom and X = 1525 is close to 1.
    assert combined_p_value([0.5] * 1100) == pytest.approx(1.0)
    assert combined_p_value([0.5] * 1100) <= 1.0


def test_fisher_score_reaches_one():
    assert fisher_score(1e-100, 0.5) == 1.0


def _log_space_p_value(p_values):
    # Independent of the implementation: each Poisson term from lgamma.
    half = -sum(math.log(p) for p in p_values)
    if half == 0:
        return 1.0
    log_terms = [
        j * math.log(half) - math.lgamma(j + 1) - half
        for j in range(len(p_values))
    ]
    return min(1.0, sum(math.exp(t) for t in log_terms))


def test_four_or_more_members_match_a_log_space_computation():
    grid = (1.0,) + TAIL_GRID
    lcg = Lcg(20261001)
    for k in range(4, 13):
        for _ in range(500):
            p_values = [grid[lcg.below(len(grid))] for _ in range(k)]
            assert combined_p_value(p_values) == pytest.approx(
                _log_space_p_value(p_values), rel=1e-12, abs=0
            )
    half = -4 * math.log(0.05)
    expected = 0.05**4 * (1 + half + half**2 / 2 + half**3 / 6)
    assert combined_p_value([0.05] * 4) == pytest.approx(expected)


def test_fisher_score_decides_at_alpha():
    for alpha in (0.001, 0.01, 0.05):
        assert fisher_score(alpha, alpha) == pytest.approx(0.5)
        assert fisher_score(alpha / 2, alpha) > 0.5
        assert fisher_score(alpha * 2, alpha) < 0.5


def test_higher_member_scores_never_lower_the_combined_score():
    steps = [i / 20 for i in range(21)]
    for other in (0.05, 0.35, 0.95):
        scores = [
            fisher_score(
                combined_p_value(
                    [
                        tail_p_value(x, THRESHOLDS, TAIL_GRID),
                        tail_p_value(other, THRESHOLDS, TAIL_GRID),
                    ]
                ),
                0.001,
            )
            for x in steps
        ]
        assert scores == sorted(scores)


def test_score_null_tails_cover_every_strategy():
    assert list(SCORE_NULL_TAILS) == [
        s.value for s in Strategy if s not in LEARNED
    ]
    for name, row in SCORE_NULL_TAILS.items():
        assert len(row) in (0, len(TAIL_GRID)), name
        assert list(row) == sorted(row), name
        assert all(0.0 <= value <= 1.0 for value in row), name


def test_fusion_members_have_informative_tails():
    for strategy in FUSION:
        row = SCORE_NULL_TAILS[strategy.value]
        assert row[-1] > row[0]


def test_english_fusion_profile():
    assert PROFILES["english_fusion"] == tuple(FUSION)
    detector = EnsembleDetector(profile="english_fusion")
    assert detector.voting == "fisher"
    assert detector.fisher_alpha == 0.001
    assert detector.strategies == FUSION


def test_existing_profiles_keep_members_and_voting():
    legacy = (
        Strategy.MARKOV_CHAIN,
        Strategy.LOG_LIKELIHOOD_RATIO,
        Strategy.WORD_ANOMALY,
    )
    expected = {
        "english": legacy
        + (
            Strategy.MOJIBAKE,
            Strategy.KEYBOARD_ADJACENCY,
            Strategy.CONTROL_CHARACTERS,
        ),
        "english_extended": legacy
        + (
            Strategy.MOJIBAKE,
            Strategy.KEYBOARD_ADJACENCY,
            Strategy.CONTROL_CHARACTERS,
            Strategy.PATTERN_MATCHING,
            Strategy.LOCAL_ANOMALY,
            Strategy.REPETITION,
        ),
        "legacy": legacy,
        "corruption": (Strategy.MOJIBAKE, Strategy.CONTROL_CHARACTERS),
        "spoofing": (Strategy.UNICODE_SCRIPT,),
        "llm_output": (
            Strategy.REPETITION,
            Strategy.CONTROL_CHARACTERS,
            Strategy.MOJIBAKE,
            Strategy.LOCAL_ANOMALY,
        ),
    }
    assert {
        name: members
        for name, members in PROFILES.items()
        if name != "english_fusion"
    } == expected
    for name in expected:
        assert EnsembleDetector(profile=name).voting == "any"
    default = EnsembleDetector()
    assert default.profile == "english"
    assert default.voting == "any"
    assert tuple(default.strategies) == expected["english"]


@pytest.mark.parametrize("text", ENGLISH)
def test_english_fusion_keeps_english_clean(text):
    analysis = EnsembleDetector(profile="english_fusion").analyze(text)
    assert analysis.status == "clean"
    assert analysis.score < 0.5


@pytest.mark.parametrize("text", [INVENTED, MASH])
def test_english_fusion_flags_invented_text_and_mash(text):
    assert len(text) >= 60
    analysis = EnsembleDetector(profile="english_fusion").analyze(text)
    assert analysis.garbled
    assert analysis.status == "garbled"
    assert analysis.score >= 0.5


def test_english_fusion_short_text_uses_applicable_members_only():
    detector = EnsembleDetector(profile="english_fusion")
    analysis = detector.analyze("hi")
    # Cross parsing needs eight normalised characters; word lookup has no
    # minimum, so only empty input leaves the profile without evidence.
    assert [s.applicable for s in analysis.signals] == [True, True, False]
    assert analysis.status == "clean"
    for text in ("", "   "):
        analysis = detector.analyze(text)
        assert not analysis.garbled
        assert analysis.status == "insufficient_evidence"
        assert analysis.score == 0.0
        assert not any(signal.applicable for signal in analysis.signals)


def test_english_fusion_analysis_reports_every_member():
    analysis = EnsembleDetector(profile="english_fusion").analyze(INVENTED)
    assert analysis.profile == "english_fusion"
    assert [s.strategy for s in analysis.signals] == [s.value for s in FUSION]


def test_fisher_score_combines_member_tails():
    detector = EnsembleDetector(profile="english_fusion")
    analysis = detector.analyze(MASH)
    p_values = [
        tail_p_value(s.score, SCORE_NULL_TAILS[s.strategy], TAIL_GRID)
        for s in analysis.signals
        if s.applicable
    ]
    assert analysis.score == fisher_score(combined_p_value(p_values), 0.001)


def test_fisher_detector_with_five_members_matches_log_space():
    detector = EnsembleDetector(
        strategies=[
            Strategy.WORD_LOOKUP,
            Strategy.LOG_LIKELIHOOD_RATIO,
            Strategy.CROSS_PARSING,
            Strategy.NGRAM_RANK,
            Strategy.MARKOV_CHAIN,
        ],
        voting="fisher",
    )
    for text in (MASH, INVENTED, ENGLISH[1]):
        analysis = detector.analyze(text)
        p_values = [
            tail_p_value(s.score, SCORE_NULL_TAILS[s.strategy], TAIL_GRID)
            for s in analysis.signals
            if s.applicable
        ]
        assert len(p_values) == 5
        p = _log_space_p_value(p_values)
        expected = 1 - p ** (math.log(0.5) / math.log(0.001))
        assert analysis.score == pytest.approx(expected, rel=1e-12)
    assert detector.predict(MASH)
    assert not detector.predict(ENGLISH[1])


def test_fisher_predict_score_and_analyze_agree():
    detector = EnsembleDetector(profile="english_fusion")
    texts = ENGLISH + [INVENTED, MASH, "hi", ""]
    analyses = detector.analyze(texts)
    assert detector.predict(texts) == [a.garbled for a in analyses]
    assert detector.score(texts) == [a.score for a in analyses]
    assert detector.predict_proba(texts) == [a.score for a in analyses]
    for text, analysis in zip(texts, analyses):
        assert detector.predict(text) is analysis.garbled


def test_fisher_threshold_applies_to_the_score():
    loose = EnsembleDetector(profile="english_fusion", threshold=0.0)
    assert loose.predict(ENGLISH[0])
    strict = EnsembleDetector(profile="english_fusion", threshold=1.0)
    assert not strict.predict(MASH)


def test_fisher_alpha_moves_the_decision():
    detector = EnsembleDetector(
        strategies=[Strategy.WORD_LOOKUP], voting="fisher"
    )
    detector._detectors[0]._strategy_instance.evaluate = lambda features: (
        Evidence(1.0)
    )
    # A score above every threshold takes the smallest tail probability
    # the table can support.
    row = SCORE_NULL_TAILS["word_lookup"]
    p = TAIL_GRID[sum(1.0 > t for t in row) - 1]
    assert detector.analyze("anything").score == fisher_score(p, 0.001)
    lenient = EnsembleDetector(
        strategies=[Strategy.WORD_LOOKUP], voting="fisher", fisher_alpha=p
    )
    lenient._detectors[0]._strategy_instance.evaluate = lambda features: (
        Evidence(1.0)
    )
    assert lenient.analyze("anything").score == 0.5
    assert lenient.predict("anything")


@pytest.mark.parametrize("voting", [None, "any", "average"])
@pytest.mark.parametrize("alpha", [2, -1, 0, 1, float("inf")])
def test_fisher_alpha_is_validated_under_every_voting_mode(voting, alpha):
    with pytest.raises(ValueError, match="fisher_alpha"):
        EnsembleDetector(voting=voting, fisher_alpha=alpha)


@pytest.mark.parametrize("voting", [None, "fisher"])
@pytest.mark.parametrize("alpha", ["0.1", True, False, [0.1], 1j])
def test_fisher_alpha_must_be_a_real_number(voting, alpha):
    # finite_number in pygarble.validation raises ValueError, not TypeError,
    # for a value of the wrong type, as it does for every numeric option.
    with pytest.raises(ValueError, match="fisher_alpha"):
        EnsembleDetector(voting=voting, fisher_alpha=alpha)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.5, float("nan")])
def test_fisher_alpha_must_be_inside_the_unit_interval(alpha):
    with pytest.raises(ValueError, match="fisher_alpha"):
        EnsembleDetector(profile="english_fusion", fisher_alpha=alpha)


@pytest.mark.parametrize(
    "voting", ["majority", "any", "all", "average", "weighted"]
)
def test_fisher_alpha_without_fisher_voting_warns(voting):
    options = {"weights": [1.0] * 6} if voting == "weighted" else {}
    with pytest.warns(FutureWarning, match="fisher_alpha") as record:
        detector = EnsembleDetector(
            voting=voting, fisher_alpha=0.01, **options
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert detector.voting == voting


def test_weights_with_fisher_voting_warn_and_are_ignored():
    with pytest.warns(FutureWarning, match="weights"):
        weighted = EnsembleDetector(
            profile="english_fusion", weights=[5.0, 0.0, 1.0]
        )
    plain = EnsembleDetector(profile="english_fusion")
    for text in (MASH, ENGLISH[1]):
        assert weighted.analyze(text) == plain.analyze(text)


def test_explicit_voting_overrides_the_profile_default():
    detector = EnsembleDetector(profile="english_fusion", voting="any")
    assert detector.voting == "any"
    analysis = detector.analyze(MASH)
    assert analysis.score == max(s.score for s in analysis.signals)


def test_fisher_voting_on_an_existing_profile():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector = EnsembleDetector(profile="english", voting="fisher")
    assert detector.profile == "english"
    assert not detector.predict(ENGLISH[1])
    assert detector.predict(MASH)


@pytest.mark.parametrize("strategy", [s for s in Strategy if s not in LEARNED])
def test_fisher_voting_accepts_any_strategy(strategy):
    detector = EnsembleDetector(strategies=[strategy], voting="fisher")
    assert detector.profile == "custom"
    for text in (ENGLISH[1], MASH, "hi"):
        analysis = detector.analyze(text)
        assert 0.0 <= analysis.score <= 1.0
        assert detector.predict(text) is analysis.garbled


@pytest.mark.parametrize(
    "strategies",
    [
        ["word_lookup", "word_lookup"],
        [Strategy.CROSS_PARSING, "markov_chain", "cross_parsing"],
    ],
)
def test_fisher_voting_rejects_duplicate_members(strategies):
    with pytest.raises(ValueError, match="duplicate"):
        EnsembleDetector(strategies=strategies, voting="fisher")


@pytest.mark.parametrize(
    "voting", ["majority", "any", "all", "average", "weighted"]
)
def test_other_voting_modes_still_accept_duplicate_members(voting):
    weighted = voting == "weighted"
    doubled = EnsembleDetector(
        strategies=["markov_chain", "markov_chain"],
        voting=voting,
        weights=[1.0, 2.0] if weighted else None,
    )
    assert doubled.strategies == [Strategy.MARKOV_CHAIN] * 2
    single = EnsembleDetector(
        strategies=["markov_chain"],
        voting=voting,
        weights=[1.0] if weighted else None,
    )
    for text in (MASH, ENGLISH[1]):
        analysis = doubled.analyze(text)
        assert len(analysis.signals) == 2
        assert analysis.score == single.analyze(text).score
        assert analysis.garbled == single.analyze(text).garbled


def test_fisher_voting_without_applicable_members():
    detector = EnsembleDetector(
        strategies=[Strategy.CROSS_PARSING, Strategy.WORD_LOOKUP],
        voting="fisher",
    )
    analysis = detector.analyze("")
    assert analysis.status == "insufficient_evidence"
    assert analysis.score == 0.0
    assert not detector.predict("")


@pytest.mark.parametrize(
    "clone",
    [
        lambda d: pickle.loads(pickle.dumps(d)),
        copy.copy,
        copy.deepcopy,
    ],
    ids=["pickle", "copy", "deepcopy"],
)
def test_fisher_detector_survives_pickle_and_copy(clone):
    detector = EnsembleDetector(profile="english_fusion", fisher_alpha=0.01)
    twin = clone(detector)
    assert twin.voting == "fisher"
    assert twin.fisher_alpha == 0.01
    for text in (MASH, INVENTED, *ENGLISH, "", "hi"):
        assert twin.analyze(text) == detector.analyze(text)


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


def test_tail_tables_load_only_for_fisher_voting():
    code = """
import sys
from pygarble import EnsembleDetector
for profile in ("english", "english_extended", "legacy", "corruption",
                "spoofing", "llm_output"):
    EnsembleDetector(profile=profile).analyze("hello world qxzjkwpv")
EnsembleDetector(
    strategies=["markov_chain", "word_lookup"], voting="average"
).analyze("hello world")
assert 'pygarble.data.calibration' not in sys.modules
EnsembleDetector(strategies=["word_lookup"], voting="fisher")
assert 'pygarble.data.calibration' in sys.modules
"""
    result = _run_in_checkout(code)
    assert result.returncode == 0, result.stderr
