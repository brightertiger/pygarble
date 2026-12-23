"""The stability check runs, and fails when a limit is out of reach."""

import json

import pytest


def test_check_fails_and_names_the_row_over_its_limit(tmp_path, capsys):
    stability = pytest.importorskip(
        "conformance.stability",
        reason="conformance/ is not shipped in sdist",
    )
    limits = stability.load("stability_limits.json")
    for group in limits["profile_flips"].values():
        group.update(clean=100, gibberish=100)
    for rule in limits["strategies"].values():
        rule["limit"] = 100
    limits["language_flagged"] = dict.fromkeys(stability.LANGUAGES, 100)
    limits["unedited_flagged"] = {"clean": {"max": 100}, "gibberish": {}}
    path = tmp_path / "limits.json"
    arguments = ["--check", "--sample", "3", "--limits", str(path)]

    path.write_text(json.dumps(limits), encoding="utf-8")
    assert stability.main(arguments) == 0

    limits["profile_flips"]["one digit"]["gibberish"] = -1
    limits["unedited_flagged"]["gibberish"]["min"] = 101
    path.write_text(json.dumps(limits), encoding="utf-8")
    capsys.readouterr()
    assert stability.main(arguments) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 2
    assert "(flagged unedited), gibberish" in errors[0]
    assert "one digit, gibberish" in errors[1]
