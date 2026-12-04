"""HexString: paths and identifiers are not base64."""

import pytest

from pygarble import GarbleDetector, Strategy


@pytest.mark.parametrize(
    "text",
    [
        "/usr/local/bin/python3",
        "src/components/HeaderView",
        "getUserAccountBalanceV2",
        "some/path/withDigits1/x",
    ],
)
def test_paths_and_identifiers_are_clean(text):
    assert GarbleDetector(Strategy.HEX_STRING).score(text) < 0.5


@pytest.mark.parametrize(
    "text",
    [
        "aGVsbG8gd29ybGQgdGhpcyBpcw==",
        "U29tZSByYW5kb20gYmFzZTY0IHN0cmluZw",
        "4f8a9b2c1d3e5f6a7b8c9d0e",
    ],
)
def test_real_base64_and_hex_still_fire(text):
    assert GarbleDetector(Strategy.HEX_STRING).score(text) >= 0.5


class TestHexStringRegressions:
    """Long words and digit-only runs are not hex/base64."""

    @pytest.mark.parametrize(
        "text",
        [
            "internationalization",
            "electroencephalography",
        ],
    )
    def test_long_words_not_base64(self, text):
        detector = GarbleDetector(Strategy.HEX_STRING)
        assert detector.predict_proba(text) < 0.2

    def test_real_base64_still_flagged(self):
        detector = GarbleDetector(Strategy.HEX_STRING)
        assert detector.predict_proba("aGVsbG8gd29ybGQgdGhpcyBpcw==") >= 0.5

    @pytest.mark.parametrize(
        "text",
        [
            "4111111111111111",  # card-number-like
            "12345678901234567890",  # digit run
        ],
    )
    def test_digit_runs_not_hex(self, text):
        detector = GarbleDetector(Strategy.HEX_STRING)
        assert detector.predict_proba(text) < 0.5

    def test_hex_run_still_flagged(self):
        detector = GarbleDetector(Strategy.HEX_STRING)
        assert detector.predict_proba("4f8a9b2c1d3e5f6a7b8c9d0e") >= 0.5

    def test_hexy_english_words_not_pooled(self):
        detector = GarbleDetector(Strategy.HEX_STRING)
        assert detector.predict_proba("deed dad added a bad decade face") < 0.2

    @pytest.mark.parametrize(
        "text",
        [
            "5d41402abc4b2a76b9719d911017c592",  # MD5
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855",  # SHA256
        ],
    )
    def test_real_hashes_still_flagged(self, text):
        detector = GarbleDetector(Strategy.HEX_STRING)
        assert detector.predict_proba(text) >= 0.7
