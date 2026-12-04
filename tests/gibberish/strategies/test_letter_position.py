"""LetterPosition: dictionary words and acronyms are exempt."""

import pytest

from pygarble import GarbleDetector, Strategy
from pygarble.strategies.letter_position import LetterPositionStrategy


@pytest.mark.parametrize(
    "text",
    [
        "Czech svelte vlog",
        "Save as PDF or JPG",
        "speed 60 mph at 3000 rpm",
        "Gnocchi for dinner",
    ],
)
def test_real_words_and_acronyms_are_clean(text):
    assert GarbleDetector(Strategy.LETTER_POSITION).predict(text) is False


def test_novel_violations_still_fire():
    detector = GarbleDetector(Strategy.LETTER_POSITION)
    assert detector.predict("wordj endq") is True
    assert detector.predict("xjword bwtext") is True


def test_zero_threshold_is_rejected():
    # GarbleDetector's own ``threshold`` is the decision cut-off, where
    # 0.0 is legal; the strategy threshold arrives via strategy_kwargs.
    with pytest.raises(ValueError, match="threshold"):
        GarbleDetector(
            Strategy.LETTER_POSITION, strategy_kwargs={"threshold": 0.0}
        )
    with pytest.raises(ValueError, match="threshold"):
        LetterPositionStrategy(threshold=0.0)


class TestLetterPositionStrategy:
    """Tests for LETTER_POSITION strategy."""

    def test_detects_invalid_endings(self):
        """Should detect words ending in impossible letters."""
        detector = GarbleDetector(Strategy.LETTER_POSITION)

        # Words ending in j, q are impossible
        assert detector.predict("wordj endq") is True

    def test_detects_invalid_starts(self):
        """Should detect words starting with impossible pairs."""
        detector = GarbleDetector(Strategy.LETTER_POSITION)

        # Impossible word starts
        assert detector.predict("xjword bwtext") is True

    def test_allows_normal_text(self):
        """Should NOT flag normal English text."""
        detector = GarbleDetector(Strategy.LETTER_POSITION)

        assert detector.predict("Strange strings") is False
        assert detector.predict("Through the threshold") is False
        assert detector.predict("Screen and strength") is False

    def test_allows_uncommon_but_valid_words(self):
        """Should allow uncommon but valid word patterns."""
        detector = GarbleDetector(Strategy.LETTER_POSITION)

        # Unusual starts that ARE valid
        assert detector.predict("Gnocchi for dinner") is False
        assert detector.predict("Pneumonia treatment") is False
        assert detector.predict("Pterodactyl fossil") is False


class TestLetterPositionRegressions:
    """Proper nouns and acronyms must not be flagged."""

    @pytest.mark.parametrize(
        "text",
        [
            "McDonald",
            "Nguyen",
            "Iraq",
            "FBI",
            "Dvorak",
            "Mrs Nguyen met Mr McDonald in Iraq",
        ],
    )
    def test_proper_nouns_not_flagged(self, text):
        detector = GarbleDetector(Strategy.LETTER_POSITION)
        assert detector.predict_proba(text) < 0.5
        assert detector.predict(text) is False

    @pytest.mark.parametrize(
        "text",
        [
            "vbnmpo zxqwer wqpzj",
            "zxqwj vbnmk",
            "xjword bwtext",
        ],
    )
    def test_gibberish_still_flagged(self, text):
        detector = GarbleDetector(Strategy.LETTER_POSITION)
        assert detector.predict_proba(text) >= 0.5
