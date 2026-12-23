"""Direct BaseStrategy use goes through the same evaluate() contract."""

import pytest

from pygarble.strategies import (
    FunctionWordDensityStrategy,
    PronouncabilityStrategy,
    PronounceabilityStrategy,
)
from pygarble.strategies.base import BaseStrategy


def test_legacy_predict_proba_respects_applicability():
    strategy = FunctionWordDensityStrategy()
    assert strategy.applicable("hi") is False
    assert strategy.predict_proba("hi") == 0.0
    assert strategy.predict("hi") is False


def test_legacy_predict_agrees_with_evaluate():
    from pygarble.preprocessing import TextFeatures

    strategy = FunctionWordDensityStrategy()
    text = "xkrf plmq bvzt nwsd jghc trbn mkpl qwer asdf zxcv poiu lkjh mnbv"
    assert (
        strategy.predict_proba(text)
        == strategy.evaluate(TextFeatures(text)).score
    )


def test_pronounceability_alias_is_same_class():
    assert PronounceabilityStrategy is PronouncabilityStrategy


class _OutOfRangeStrategy(BaseStrategy):
    def _predict_proba_impl(self, text: str) -> float:
        return 1.5


def test_legacy_predict_proba_rejects_out_of_range_score():
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        _OutOfRangeStrategy().predict_proba("hello")


class _TextOnlyStrategy(BaseStrategy):
    """Third-party style: the text hooks and nothing else."""

    def applicable(self, text: str) -> bool:
        return "skip" not in text

    def _predict_proba_impl(self, text: str) -> float:
        return min(1.0, len(self._novel_words(text)) / 4)


class _HalvedPronounceability(PronounceabilityStrategy):
    def _predict_proba_impl(self, text: str) -> float:
        return super()._predict_proba_impl(text) / 2


def test_text_only_subclasses_keep_working():
    from pygarble.preprocessing import TextFeatures

    text = "fooBar-xkcdqz hello"
    strategy = _TextOnlyStrategy()
    assert strategy.predict_proba(text) == 0.0
    # The hooks see the text with allowlisted words blanked, which leaves
    # "xkcdqz" as a plain word.
    allowed = TextFeatures(text, frozenset({"foobar"}))
    assert strategy.evaluate(allowed).score == 0.25
    assert not strategy.evaluate(TextFeatures("skip xkcdqz")).applicable
    mash = "xkcdq qwfpg zxcvb"
    whole = PronounceabilityStrategy().predict_proba(mash)
    assert whole == pytest.approx(0.9584298259693211, rel=1e-12)
    # The hook answers for each word (.495, .5, .5) and the shared layer adds
    # the answers up, so half the answer is not half the score.
    halved = _HalvedPronounceability().predict_proba(mash)
    assert halved == pytest.approx(0.8677896886166412, rel=1e-12)
