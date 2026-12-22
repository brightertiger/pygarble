"""Regression tests for the audited command-line bugs."""

import json
import sys

import pytest

import pygarble.cli as cli


def test_closed_stdin_is_an_input_error(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", None)
    assert cli.main(["check"]) == cli.EXIT_ERROR
    assert capsys.readouterr().err == (
        "pygarble: cannot read stdin: it is closed\n"
    )


def test_deeply_nested_json_is_reported_per_line(capsys, tmp_path):
    path = tmp_path / "rows.jsonl"
    deep = "[" * 200_000 + "]" * 200_000
    path.write_text(f'{{"msg": "hi", "x": {deep}}}\n{{"msg": "hello"}}\n')
    assert cli.main(["check", "--field", "msg", str(path)]) == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.err == "line 1: JSON is nested too deeply\n"
    assert json.loads(captured.out)["msg"] == "hello"


def test_unexpected_exception_never_exits_as_garbled(capsys, monkeypatch):
    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "run_texts", broken)
    assert cli.main(["check", "-t", "hello"]) == cli.EXIT_ERROR
    assert "RuntimeError: boom" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, message",
    [
        (["check", "g.txt", "-t", "hello world"], "--text"),
        (["check", "--field", "msg", "--format", "tsv"], "--field"),
    ],
)
def test_conflicting_arguments_are_usage_errors(capsys, argv, message):
    assert cli.main(argv) == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


def test_field_replaces_only_an_earlier_pygarble_result(capsys, tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"msg": "hello world"}\n')
    argv = ["check", "--field", "msg", str(path)]
    assert cli.main(argv) == cli.EXIT_OK
    first = capsys.readouterr().out
    path.write_text(first)
    assert cli.main(argv) == cli.EXIT_OK
    assert capsys.readouterr().out == first
    path.write_text('{"msg": "hello world", "pygarble": "my note"}\n')
    assert cli.main(argv) == cli.EXIT_ERROR
    assert "'pygarble'" in capsys.readouterr().err


def test_unknown_strategy_lists_the_choices(capsys):
    argv = ["check", "--strategy", "nope", "-t", "hello"]
    assert cli.main(argv) == cli.EXIT_ERROR
    assert "unknown strategy: nope; choose from" in capsys.readouterr().err
