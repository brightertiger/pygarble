"""The screening CLI processes whole documents without source-text logs."""

import errno
import gc
import io
import json
import subprocess
import sys

import pytest

from pygarble.screening import cli


def run(*args, text=""):
    # Bytes both ways: text=True would send "\r\n" on Windows and decode
    # the output with universal newlines, hiding line-ending changes.
    result = subprocess.run(
        [sys.executable, "-m", "pygarble.screening", *args],
        input=text.encode("utf-8"),
        capture_output=True,
    )
    return subprocess.CompletedProcess(
        result.args,
        result.returncode,
        result.stdout.decode("utf-8"),
        result.stderr.decode("utf-8", "replace"),
    )


def test_scan_is_findings_only_unless_explicitly_requested():
    text = "mail jane@example.com\n"
    result = run("scan", text=text)
    assert result.returncode == 1
    assert "jane@example.com" not in result.stdout + result.stderr
    assert json.loads(result.stdout)["findings"][0]["kind"] == "email"
    result = run("scan", "--include-text", text=text)
    assert json.loads(result.stdout)["text"] == text


def test_multiline_key_body_is_redacted_from_stdin_and_file(tmp_path):
    text = (
        "before\n-----BEGIN PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA1234567890abcdef\n"
        "-----END PRIVATE KEY-----\nafter\n"
    )
    result = run("redact", text=text)
    assert result.returncode == 0
    assert result.stdout == "before\n[PRIVATE_KEY]\nafter\n"
    source = tmp_path / "input.txt"
    # Bytes, so the file holds LF on every platform as stdin did.
    source.write_bytes(text.encode("utf-8"))
    assert run("redact", str(source)).stdout == result.stdout
    assert (
        run("redact", "--categories", "secrets", str(source)).stdout
        == result.stdout
    )


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
def test_redact_keeps_line_endings_byte_for_byte(tmp_path, eol):
    # Binary pipes: text=True would decode universal newlines and hide
    # translated or doubled line breaks.
    doc = eol.join([b"before", b"key AKIAIOSFODNN7EXAMPLE", b"after", b""])
    want = eol.join([b"before", b"key [AWS_ACCESS_KEY_ID]", b"after", b""])
    command = [sys.executable, "-m", "pygarble.screening", "redact"]
    piped = subprocess.run(command, input=doc, capture_output=True)
    assert (piped.returncode, piped.stdout) == (0, want)
    source = tmp_path / "doc.txt"
    source.write_bytes(doc)
    read = subprocess.run(command + [str(source)], capture_output=True)
    assert (read.returncode, read.stdout) == (0, want)


def test_gibberish_is_not_part_of_screening_cli():
    result = run("scan", text="qxzjkwpv bnmqwer zzxqv")
    assert result.returncode == 0
    assert json.loads(result.stdout)["findings"] == []


@pytest.mark.parametrize(
    "args",
    [
        ("--max-input-length", "4"),
        ("--categories", "gibberish"),
        ("--backends", "unknown"),
        ("--backend-options", "[]"),
        ("--backend-options", "invalid"),
        ("--categories", "pii,"),
        (
            "--backends",
            "gitleaks",
            "--backend-options",
            '{"gitleaks":{"executable":"/missing/gitleaks"}}',
        ),
    ],
)
def test_errors_do_not_emit_clean_results_or_source(args):
    result = run("scan", *args, text="secret-sensitive-value")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "secret-sensitive-value" not in result.stderr


def test_empty_document():
    result = run("scan")
    assert result.returncode == 0
    assert json.loads(result.stdout) == {
        "flagged": False,
        "length": 0,
        "findings": [],
    }


def test_failure_classes_have_distinct_fixed_messages(tmp_path):
    secret = "secret-sensitive-value"
    missing = run("scan", str(tmp_path / "nope.txt"))
    assert "cannot read input file" in missing.stderr
    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe" + secret.encode())
    assert "not valid UTF-8" in run("scan", str(bad_utf8)).stderr
    large = run("scan", "--max-input-length", "4", text=secret)
    assert "--max-input-length" in large.stderr
    option = run("scan", "--backend-options", "[]", text=secret)
    assert "invalid option value" in option.stderr
    for result in (missing, large, option):
        assert result.returncode == 2 and secret not in result.stderr


def test_version_and_option_help():
    assert run("--version").stdout.startswith("pygarble-screen ")
    helptext = run("--help").stdout
    assert "--min-confidence MIN_CONFIDENCE" in helptext
    assert "lowest finding confidence" in helptext


def test_screen_cli_exits_zero_when_reader_closes_pipe(tmp_path):
    # F4: `pygarble-screen scan ... | head` is not a failed scan.
    doc = tmp_path / "big.txt"
    doc.write_text(
        " ".join(f"user{i}@example.com" for i in range(20000)),
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "pygarble.screening", "scan"] + [str(doc)] * 4,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    proc.stdout.read(1)
    proc.stdout.close()
    err = proc.stderr.read().decode()
    assert proc.wait(timeout=120) == 0, err
    assert "screening failed" not in err


class _FullDisk(io.RawIOBase):
    def writable(self):
        return True

    def write(self, data):
        raise OSError(errno.ENOSPC, "No space left on device")


def test_output_write_failure_exits_two_and_leaves_stdout_open(
    monkeypatch, tmp_path
):
    stdout = io.TextIOWrapper(io.BufferedWriter(_FullDisk(), 16))
    stderr = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.stderr", stderr)
    doc = tmp_path / "doc.txt"
    doc.write_bytes(b"key AKIAIOSFODNN7EXAMPLE\n")
    assert cli.main(["redact", str(doc)]) == 2
    gc.collect()
    assert "cannot write output" in stderr.getvalue()
    assert "backend" not in stderr.getvalue()
    assert not stdout.closed
