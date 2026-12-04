"""Standalone screening, compatibility, custom detectors and failures."""

import subprocess
import sys

import pytest

from pygarble import Scanner as LegacyScanner
from pygarble.screening import BackendError, Finding, Scanner, redact, scan
from pygarble.screening.base import optional_module


def test_screening_import_and_scan_do_not_load_gibberish_or_extras():
    code = """
import sys
from pygarble.screening import Scanner
s = Scanner()
assert s.scan('mail jane@example.com').kinds() == ('email',)
assert not s.scan('qxzjkwpv bnmqwer zzxqv').flagged
for name in ('pygarble.ensemble', 'pygarble.registry',
             'pygarble.gibberish.ensemble', 'pygarble.gibberish.registry',
             'pygarble.gibberish.strategies', 'pygarble.data.words',
             'phonenumbers',
             'stdnum', 'detect_secrets', 'spacy', 'numpy'):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_screening_and_legacy_rules_agree():
    text = "key AKIAIOSFODNN7EXAMPLE; mail a@b.co; damn"
    legacy = LegacyScanner(categories=["secrets", "pii", "profanity"])
    current = Scanner()
    assert current.scan(text) == legacy.scan(text)
    assert current.redact(text) == legacy.redact(text)
    assert LegacyScanner().scan("qxzjkwpv bnmqwer zzxqv").flagged


def test_convenience_batch_and_iter():
    texts = ["hello", "mail a@b.co", "damn"]
    scanner = Scanner()
    expected = [scan(text) for text in texts]
    assert scanner.scan_batch(texts) == expected
    assert list(scanner.iter_scan(iter(texts))) == expected
    assert redact("mail a@b.co").text == "mail [EMAIL]"


def test_screening_filters_and_profanity_tiers():
    assert not Scanner(profanity_tiers=["strong"]).scan("damn").flagged
    assert not Scanner(profanity_allowlist=["damn"]).scan("damn").flagged
    assert Scanner(kinds=["email"]).scan("a@b.co damn").kinds() == ("email",)
    report = Scanner(min_confidence=1).scan("a@b.co")
    assert report.findings and not report.flagged
    assert Scanner(min_confidence=1).redact("a@b.co").text == "a@b.co"


@pytest.mark.parametrize(
    "options",
    [
        {"categories": ["gibberish"]},
        {"categories": []},
        {"categories": "pii"},
        {"backends": "stdnum"},
        {"backends": ["unknown"]},
        {"kinds": ["unknown"]},
        {"kinds": []},
        {"locales": ["unknown"]},
        {"builtin": False},
        {"backend_options": {"stdnum": {}}},
        {"categories": ["profanity"], "backends": ["stdnum"]},
        {"kinds": ["high_entropy_string"]},
    ],
)
def test_bad_configuration(options):
    with pytest.raises(ValueError):
        Scanner(**options)


def test_input_limit_and_type():
    scanner = Scanner(max_input_length=4)
    with pytest.raises(ValueError, match="max_input_length"):
        scanner.scan("hello")
    with pytest.raises(TypeError):
        scanner.scan(None)


class CustomDetector:
    category = "pii"
    kinds = frozenset({"customer_id"})

    def detect(self, text):
        start = text.find("ID123")
        if start < 0:
            return ()
        return (
            Finding("pii", "customer_id", start, start + 5, 0.9, "customer"),
        )


def test_custom_detector_unicode_redaction_and_filters():
    scanner = Scanner(detectors=[CustomDetector()], builtin=False)
    text = "é😀 ID123 end"
    assert scanner.redact(text).text == "é😀 [CUSTOMER_ID] end"
    assert scanner.redact(text, mode="mask").text == "é😀 ***** end"
    with pytest.raises(ValueError, match="nothing to scan"):
        Scanner(
            detectors=[CustomDetector()],
            builtin=False,
            exclude_kinds=["customer_id"],
        )


def test_backend_failures_do_not_leak_or_return_clean():
    class Broken(CustomDetector):
        def detect(self, text):
            raise RuntimeError("secret=" + text)

    scanner = Scanner(detectors=[Broken()])
    with pytest.raises(BackendError) as caught:
        scanner.scan("sensitive-value")
    assert "sensitive-value" not in str(caught.value)
    assert caught.value.__suppress_context__


@pytest.mark.parametrize(
    "finding",
    [
        Finding("pii", "customer_id", -1, 2, 0.9, "custom"),
        Finding("pii", "customer_id", 0, 999, 0.9, "custom"),
        Finding("pii", "customer_id", 0, 0, 0.9, "custom"),
        Finding("secrets", "customer_id", 0, 2, 0.9, "custom"),
        Finding("pii", "customer_id", 0, 2, float("nan"), "custom"),
    ],
)
def test_invalid_backend_spans_and_scores_fail_closed(finding):
    class Broken(CustomDetector):
        def detect(self, text):
            return (finding,)

    with pytest.raises(BackendError):
        Scanner(detectors=[Broken()]).redact("ID123")


def test_duplicate_same_kind_spans_keep_stronger_evidence():
    class Weak(CustomDetector):
        def detect(self, text):
            return (Finding("pii", "customer_id", 0, 5, 0.6, "weak"),)

    scanner = Scanner(builtin=False, detectors=[Weak(), CustomDetector()])
    findings = scanner.scan("ID123").findings
    assert len(findings) == 1
    assert findings[0].confidence == 0.9


def test_optional_module_names_missing_setuptools(tmp_path, monkeypatch):
    # H4: python-stdnum on 3.8 imports pkg_resources; say so, not the extra.
    package = tmp_path / "fake_stdnum_backend"
    package.mkdir()
    (package / "__init__.py").write_text("import pkg_resources\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "pkg_resources", None)
    with pytest.raises(ImportError, match="setuptools") as info:
        optional_module("fake_stdnum_backend", "stdnum")
    assert "pygarble[stdnum]" not in str(info.value)
    with pytest.raises(ImportError, match=r"pygarble\[stdnum\]"):
        optional_module("no_such_backend_module", "stdnum")


def test_top_level_scanner_takes_the_screening_options():
    import pygarble

    class Unhashable(CustomDetector):
        __hash__ = None

    text = "mail a@b.co ID123 damn qxzjkwpv bnmqwer zzxqv"
    full = LegacyScanner(
        detectors=[CustomDetector()], profanity_tiers=["mild"]
    )
    assert full.scan(text).kinds() == (
        "customer_id",
        "email",
        "garbled",
        "profanity",
    )
    only = LegacyScanner(detectors=[CustomDetector()], builtin=False)
    assert only.scan(text).kinds() == ("customer_id",)
    assert (
        only.scan(text).findings
        == Scanner(detectors=[CustomDetector()], builtin=False)
        .scan(text)
        .findings
    )
    # An unhashable option value skips the module-level scanner cache.
    report = pygarble.scan(text, detectors=[Unhashable()], builtin=False)
    assert report.kinds() == ("customer_id",)


def test_module_scan_does_not_cache_custom_detectors():
    import pygarble
    from pygarble import scanner as module

    class Finder:
        category = "pii"
        kinds = frozenset({"customer_id"})

        def __init__(self, needle):
            self.needle = needle

        def __eq__(self, other):
            return isinstance(other, Finder)

        def __hash__(self):
            return 0

        def detect(self, text):
            start = text.find(self.needle)
            if start < 0:
                return ()
            end = start + len(self.needle)
            return (Finding("pii", "customer_id", start, end, 0.9, "c"),)

    module._CACHE.clear()
    text = "ID123 and ID999"
    first = pygarble.scan(text, detectors=[Finder("ID123")], builtin=False)
    second = pygarble.scan(text, detectors=[Finder("ID999")], builtin=False)
    assert [f.start for f in first.findings] == [0]
    assert [f.start for f in second.findings] == [10]
    assert not module._CACHE


def test_top_level_scanner_always_validates_profanity_tiers():
    with pytest.raises(ValueError, match="tiers"):
        LegacyScanner(categories=["pii"], profanity_tiers=["nope"])
    with pytest.raises(ValueError, match="tiers"):
        Scanner(categories=["pii"], profanity_tiers=["nope"])


def test_python_dash_m_pygarble_cli_runs_the_cli():
    result = subprocess.run(
        [sys.executable, "-m", "pygarble.cli", "check", "-t", "hello world"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "clean\thello world\n"
