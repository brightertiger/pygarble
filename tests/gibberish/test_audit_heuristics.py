"""Regressions from the audit of the character-level heuristics."""

import time
import unicodedata

import pytest

from pygarble import GarbleDetector, Strategy
from pygarble.strategies.bigram_probability import BigramProbabilityStrategy
from pygarble.strategies.letter_frequency import LetterFrequencyStrategy
from pygarble.strategies.pronounceability import PronounceabilityStrategy

UUID = "550e8400-e29b-41d4-a716-446655440000"


def score(strategy, text, **options):
    return GarbleDetector(strategy, **options).predict_proba(text)


@pytest.mark.parametrize(
    "strategy", [Strategy.PATTERN_MATCHING, Strategy.REPETITION]
)
def test_long_non_letter_run_is_linear(strategy):
    started = time.perf_counter()
    score(strategy, "a" + "1" * 100_000 + "a")
    # Took over 20 seconds when quadratic; generous for slow CI machines
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "text",
    [
        "Мы используем Python, потому что Python удобен и Python быстрый",
        "我们用Python写代码,Python很好,Python很快",
    ],
)
def test_repetition_counts_words_in_every_script(text):
    assert score(Strategy.REPETITION, text) < 0.5
    assert score(Strategy.REPETITION, "Python Python Python") == 1.0


def test_vowel_ratio_exempts_punctuated_acronyms():
    for text in ("HTML CSS", "HTML, CSS", "(HTTP)"):
        assert score(Strategy.VOWEL_RATIO, text) == 0.0
    assert score(Strategy.VOWEL_RATIO, "(QWRTPZXCV)") >= 0.5
    # Dropping "NL" and "ISO" must not leave a vowelless "nl" to flag
    locale = "'nl_nl': 'nl_NL.ISO8859-1',"
    assert score(Strategy.VOWEL_RATIO, locale) == 0.0


@pytest.mark.parametrize("length", [9, 12, 20, 40])
def test_more_affixes_never_raise_the_score(length):
    scores = [
        score(
            Strategy.AFFIX_DETECTION,
            " ".join(["teaching"] * count + ["book"] * (length - count)),
        )
        for count in range(length + 1)
    ]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.3 and scores[-1] == 0.0


def test_uuid_in_prose_is_not_hex_garble():
    prose = f"Please check order {UUID} before the end of the day"
    assert score(Strategy.HEX_STRING, UUID) == 0.8
    assert score(Strategy.HEX_STRING, prose) == 0.0
    assert score(Strategy.HEX_STRING, f"{UUID} {UUID} {UUID}") == 0.8
    # Only the UUID is exempt, not the hash beside it
    digest = "5d41402abc4b2a76b9719d911017c592"
    assert score(Strategy.HEX_STRING, f"{prose} {digest}") == 0.9


def test_combining_marks_are_not_symbols():
    assert score(Strategy.SYMBOL_RATIO, "मुझे हिंदी में किताबें पढ़ना") == 0.0
    decomposed = unicodedata.normalize("NFD", "résumé")
    assert score(Strategy.SYMBOL_RATIO, decomposed) == 0.0


def test_underscore_form_lines_collapse_like_hyphens():
    form = "Name: ________ Date: ________"
    assert score(Strategy.SYMBOL_RATIO, form) == score(
        Strategy.SYMBOL_RATIO, form.replace("_", "-")
    )


def test_pronounceability_abstains_on_other_scripts():
    strategy = PronounceabilityStrategy()
    assert not strategy.applicable("नमस्ते दुनिया")
    assert strategy.predict_proba("नमस्ते दुनिया") == 0.0
    # Foreign words beside Latin garble neither hide nor add evidence
    assert strategy.predict("привет xkcdq qwfpz")


def test_accents_do_not_break_letter_runs():
    assert score(Strategy.VOWEL_PATTERN, "xaéiou") == score(
        Strategy.VOWEL_PATTERN, "xaeiou"
    )
    assert score(Strategy.CONSONANT_SEQUENCE, "bcdfǵhjk") == score(
        Strategy.CONSONANT_SEQUENCE, "bcdfghjk"
    )


def test_max_pattern_repeat_of_one_ignores_plain_text():
    text = "hello world today"
    assert score(Strategy.REPETITION, text, max_pattern_repeat=1) == 0.0
    # Keyboard mashing in threes stays flagged by default
    assert score(Strategy.REPETITION, "asdasdasd") >= 0.5


def test_bigram_decision_lands_on_the_threshold():
    # Three impossible bigrams (bq, qx, xz) in eleven: a ratio of 0.27
    text = "bqxzarenites"
    assert BigramProbabilityStrategy().predict(text)
    assert BigramProbabilityStrategy(threshold=3 / 11).predict(text)
    # Flagged at 0.25 whatever the setting was when the mapping was off
    assert not BigramProbabilityStrategy(threshold=0.3).predict(text)


def test_letter_frequency_decision_lands_on_the_threshold():
    text = "it is amazing how true this is! #healthyeating #eathealthy"
    strategy = LetterFrequencyStrategy()
    letters = "".join(strategy._novel_words(text))
    distance = strategy._calculate_chi_squared(letters) / len(letters)
    assert LetterFrequencyStrategy(deviation_threshold=distance).predict(text)
    above = LetterFrequencyStrategy(deviation_threshold=distance * 1.01)
    assert not above.predict(text)
    # The default keeps ordinary hashtags clean
    assert 1.0 < distance < 2.0 and not strategy.predict(text)


@pytest.mark.parametrize(
    "strategy",
    [
        Strategy.NGRAM_FREQUENCY,
        Strategy.KEYBOARD_PATTERN,
        Strategy.LETTER_FREQUENCY,
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        "मुझे चाय पसंद है",
        "मुझे Python पसंद है और मैं रोज़ code लिखता हूँ",
        "বাংলাদেশের রাজধানী ঢাকা এবং এখানে অনেক মানুষ বাস করে",
        "วันนี้อากาศดีมาก เราจึงไปตลาดกัน",
        "இன்று வானிலை மிகவும் நன்றாக உள்ளது, அதனால் நாங்கள் போகிறோம்",
    ],
)
def test_english_letter_statistics_skip_other_scripts(strategy, text):
    assert score(strategy, text) < 0.5
