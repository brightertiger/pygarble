"""Frozen detector outputs that every implementation must reproduce.

Inputs are golden_inputs.json, a seeded sample of the preprint benchmark's
open dataset, followed by the hand-written EDGE_INPUTS below. Rows are JSONL:
text, profile, garbled, score (12 decimals), status and spans as
[start, end, reason] with code-point offsets.

The profiles use 12 of the strategies and two voting modes, so
golden_strategies.jsonl freezes the rest: each strategy alone, the other
voting modes, and allowlists. Its rows are [configuration, input number,
garbled, score], the number counting strategy_texts() from 0 and a null
score meaning the text was not applicable. Scores are at full precision.

Regenerate with --write only when a behaviour change is intended; --check
is run in CI.
"""

import argparse
import hashlib
import itertools
import json
import operator
import os
import platform
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pygarble import EnsembleDetector, GarbleDetector, Strategy  # noqa: E402
from pygarble.ensemble import PROFILES  # noqa: E402

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "golden_inputs.json"
OUTPUT = ROOT / "golden.jsonl"
CHECKSUM = ROOT / "golden.sha256"
STRATEGY_OUTPUT = ROOT / "golden_strategies.jsonl"
STRATEGY_CHECKSUM = ROOT / "golden_strategies.sha256"
# The machine that wrote golden_strategies.jsonl, where it must match exactly.
# Update this if --write is ever run on another kind of machine.
WRITTEN_ON = ("Darwin", "arm64")

EDGE_INPUTS = [
    "",
    "   ",
    "a",
    "\U0001f44d\U0001f44f\U0001f64f",
    "你好世界",
    "Привет мир",
    "مرحبا بالعالم",
    "CafÃ© crÃ¨me",
    "result ��",
    "hello\x00world",
    "ab" * 2500,
    "https://example.com/path?q=1",
    "/usr/local/bin/python3",
    "4f8a9b2c1d3e5f6a7b8c9d0e",
    "aGVsbG8gd29ybGQgdGhpcyBpcw==",
    "123e4567-e89b-12d3-a456-426614174000",
    "don’t stop believin’",
    "Alice Nguyen and Priya Ramaswamy",
    "NASA FBI NATO UNESCO",
    "Order 000123 shipped 2026-09-26 at 10:00",
    "pаypal login",
    "café latté",
    "test test test",
    "please review qxzkvbwqe\u0301 qzxkvjwp before delivery",
    (
        "Sure. To rotate the logs, set the handler to RotatingFileHandler "
        "with a maximum size of ten megabytes and keep five backups. "
        "Restart the service afterwards and confirm that the new file is "
        "being written. If nothing appears, check the permissions first."
    ),
    # Everyday chat, tech tokens and Latin letters NFKD leaves whole.
    "brb",
    "idk",
    "lgtm",
    "yaml",
    "npm",
    "jwt",
    "thx",
    "tmrw",
    "fyi",
    "ok",
    "lol",
    "asap",
    "btw",
    "thanks, lgtm",
    "hey can u send me the doc tmrw? thx",
    "import numpy as np; arr = np.zeros((3,3))",
    "Hi, I am Bjørn",
    "Straße",
    "encyclopædia",
    "hors d'œuvre",
    "Łukasz",
    "Søren",
    # IDs with digit runs, number tables, structured tokens and chat
    # emphasis are not garbled; mashes and loops still are.
    "see IMG20231204 attached",
    "invoice INV20240115 is due",
    "ref txn1234567 confirmed",
    "DSC00012345.jpg",
    "asdfgh",
    "qwertyuiop",
    "zxcvbnm",
    "asdfjkl;",
    "Scores: 1, 1, 1, 2",
    "timecode 00:00:00:00 start",
    "MAC ff:ff:ff:ff:ff:ff",
    "| 0 | 0 | 0 | 0 |",
    "the the the the the the the the",
    "abcabcabcabcabcabc",
    "The cat sat on the mat. " * 5,
    "hahaha that is so funny",
    "mmhmm ok",
    "sooooo good",
    "ababababababab",
    "asdfasdfasdfasdf",
    "xxxxxxxxxxxxxxxx",
    "déjà vu",
]

# Inputs only golden_strategies.jsonl uses: they reach strategies that stay
# silent on nearly all of the texts above, and the allowlist.
STRATEGY_INPUTS = [
    "pаypаl аccount lоgin",
    "аррӏе",
    "aeiouaeiou queueing",
    "xaéiou ouaieau",
    "deadbeefcafebabe0123456789abcdef",
    "sdfghj wertyu xcvbnm jhgfds",
    "bcdf\u01f5hjk strengthss",
    "I couldn't, wouldn\u2019t and shouldn`t've",
    "re\u0301sume\u0301 nai\u0308ve cafe\u0301 plokijuh",
    "(QWRTPZXCV) HTML, CSS",
    "bqxzarenites qzxj vkwq",
    "the cat the dog " * 6,
    (
        "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
        "lima mike november oscar papa quebec romeo sierra tango uniform "
        "victor whiskey yankee zulu apple banana cherry grape lemon mango "
        "orange"
    ),
    (
        "qxzjk wvbnt plokm zxqvk jwqpf bnmtr kjhgw xcvqz lkjpq wrtzx mnbqv "
        "pqzjx hgkwv tzxcq vbnjk fgqwz rtplk sdqxj zmxnq kwpvb jqzxt vkwqh "
        "bzxqj nvkpq xwzjt gqkvz ptxqw hjzkv cqwxz mkvjq dzqxp lwkzj"
    ),
    "please review qxzjk-wvbnt before friday",
    "asdfgh's report and qxzjkwpv, QXZJKWPV!",
    "asdfgh\u2019s zxqv  kjwq",
    "S\u00f8ren wrote qxzjk? Wvbnt",
    "qxzjkwpv",
]
ALLOWLIST = ["qxzjk-wvbnt", "asdfgh's", "qxzjkwpv", "zxqv kjwq", "Søren"]

# Left out of golden_strategies.jsonl: these need files that are not shipped.
UNPINNED = {Strategy.NEURAL, Strategy.SUBWORD_CLASSIFIER}
# Compared at 1e-12 everywhere: Python 3.12 made sum() of floats compensated.
VERSION_DEPENDENT = {
    "entropy_based",
    "allowlist:entropy_based",
    "voting:majority:every",
    "voting:average:every",
    "voting:weighted:every",
}


def texts():
    """Sampled dataset texts then edge inputs, first occurrence wins."""
    data = json.loads(INPUTS.read_text(encoding="utf-8"))
    seen = [row["text"] for row in data["rows"]]
    seen.extend(EDGE_INPUTS)
    return list(dict.fromkeys(seen))


def rows():
    detectors = {
        name: EnsembleDetector(profile=name) for name in sorted(PROFILES)
    }
    for text in texts():
        for name, detector in detectors.items():
            analysis = detector.analyze(text)
            yield {
                "text": text,
                "profile": name,
                "garbled": analysis.garbled,
                "score": round(analysis.score, 12),
                "status": analysis.status,
                "spans": [[s.start, s.end, s.reason] for s in analysis.spans],
            }


def render():
    return "".join(
        json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n"
        for row in rows()
    )


def strategy_texts():
    return texts() + STRATEGY_INPUTS


def strategy_configurations():
    """Configuration name, detector and the input numbers it is run on."""
    everything = range(len(strategy_texts()))
    allowed = everything[-5:]
    pinned = [s for s in Strategy if s not in UNPINNED]
    # Two members sum alike on every Python version, so these stay exact.
    pair = [Strategy.MARKOV_CHAIN, Strategy.WORD_LOOKUP]
    for strategy in pinned:
        yield strategy.value, GarbleDetector(strategy), everything
    for voting in ("majority", "all", "average", "weighted"):
        weights = [0.7, 0.2] if voting == "weighted" else None
        detector = EnsembleDetector(pair, voting=voting, weights=weights)
        yield f"voting:{voting}", detector, everything
    # primed_compression depends on the zlib build, which would move every
    # row of a vote it takes part in.
    portable = [s for s in pinned if s is not Strategy.PRIMED_COMPRESSION]
    for voting in ("majority", "average", "weighted"):
        weights = None
        if voting == "weighted":
            weights = [(i % 7 + 1) / 10 for i in range(len(portable))]
        detector = EnsembleDetector(portable, voting=voting, weights=weights)
        yield f"voting:{voting}:every", detector, everything
    for strategy in pinned:
        detector = GarbleDetector(strategy, allowlist=ALLOWLIST)
        yield f"allowlist:{strategy.value}", detector, allowed
    detector = EnsembleDetector(allowlist=ALLOWLIST)
    yield "allowlist:english", detector, everything


def strategy_rows():
    inputs = strategy_texts()
    for name, detector, numbers in strategy_configurations():
        for number in numbers:
            analysis = detector.analyze(inputs[number])
            abstained = analysis.status == "insufficient_evidence"
            score = None if abstained else analysis.score
            yield [name, number, analysis.garbled, score]


def render_strategies():
    return "".join(json.dumps(row) + "\n" for row in strategy_rows())


def same_strategy_row(old, new):
    """Whether this machine reproduces a golden_strategies.jsonl row.

    Rows must match exactly on WRITTEN_ON, except VERSION_DEPENDENT ones.
    The C math library may differ in the last bits elsewhere, so other
    platforms, and CI on any of them, allow 1e-12. zlib-ng compresses to
    other sizes, so primed_compression is not compared under it.
    """
    *old_row, old_score = json.loads(old)
    *new_row, new_score = json.loads(new)
    if old_row[:2] != new_row[:2]:
        return False
    if "primed_compression" in old_row[0] and hasattr(zlib, "ZLIBNG_VERSION"):
        return True
    here = (platform.system(), platform.machine())
    exact = here == WRITTEN_ON and "CI" not in os.environ
    if exact and old_row[0] not in VERSION_DEPENDENT:
        return False  # the lines differ
    if None in (old_score, new_score):
        return False
    return old_row == new_row and abs(old_score - new_score) <= 1e-12


def label(line):
    """The row, with its text when it names one by number."""
    row = json.loads(line) if line.startswith("[") else None
    return f"{line}  {strategy_texts()[row[1]][:60]!r}" if row else line


def corpora():
    """Output, checksum, renderer and row comparison of each file."""
    yield OUTPUT, CHECKSUM, render, operator.eq
    yield (
        STRATEGY_OUTPUT,
        STRATEGY_CHECKSUM,
        render_strategies,
        same_strategy_row,
    )


def check():
    return max([check_corpus(*corpus) for corpus in corpora()])


def check_corpus(output, checksum, renderer, same):
    for path in (output, checksum):
        if not path.is_file():
            print(f"missing {path.name}; run --write first", file=sys.stderr)
            return 1
    expected = output.read_text(encoding="utf-8")
    if hashlib.sha256(expected.encode("utf-8")).hexdigest() != (
        checksum.read_text().strip()
    ):
        print(f"{output.name} does not match its sha256", file=sys.stderr)
        return 1
    expected_lines = expected.splitlines()
    actual_lines = renderer().splitlines()
    changed = [
        (old, new)
        for old, new in itertools.zip_longest(
            expected_lines, actual_lines, fillvalue="<missing>"
        )
        if old != new and ("<missing>" in (old, new) or not same(old, new))
    ]
    if not changed:
        print(f"{output.name} reproduced ({len(actual_lines)} rows)")
        return 0
    if len(expected_lines) != len(actual_lines):
        print(
            f"row count changed: {len(expected_lines)} committed, "
            f"{len(actual_lines)} generated",
            file=sys.stderr,
        )
    for old, new in changed[:10]:
        print(f"- {label(old)}\n+ {label(new)}", file=sys.stderr)
    print(
        f"{output.name} differs in {len(changed)} rows; run --write if "
        "intended",
        file=sys.stderr,
    )
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.write:
        for output, checksum, renderer, _ in corpora():
            content = renderer()
            output.write_text(content, encoding="utf-8")
            checksum.write_text(
                hashlib.sha256(content.encode("utf-8")).hexdigest() + "\n"
            )
            print(f"wrote {content.count(chr(10))} rows to {output.name}")
        return 0
    return check()


if __name__ == "__main__":
    sys.exit(main())
