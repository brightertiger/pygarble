"""Command-line interface: check, score, analyze, calibrate, scan, redact.

The commands live in private modules by responsibility: _io (input
reading, escaping, exit codes), _parser (the argument parser), _gibberish
(check, score, analyze, calibrate) and _scan (scan, redact). Every name
below stays importable from pygarble.cli.
"""

import sys
from typing import Any, List, Optional

from .._stdio import open_stdout, release_stdout, silence_stdout
from ._gibberish import (
    analysis_row,
    format_row,
    make_detector,
    run_calibrate,
    run_texts,
)
from ._io import (
    EXIT_ERROR,
    EXIT_GARBLED,
    EXIT_OK,
    CliError,
    escape_text,
    field_problem,
    iter_lines,
    load_allowlist,
    open_text,
    read_lines,
    read_stdin,
)
from ._parser import build_parser
from ._scan import format_scan, make_scanner, run_scan, scan_row

__all__ = [
    "EXIT_OK",
    "EXIT_GARBLED",
    "EXIT_ERROR",
    "CliError",
    "read_lines",
    "open_text",
    "load_allowlist",
    "read_stdin",
    "iter_lines",
    "escape_text",
    "field_problem",
    "silence_stdout",
    "build_parser",
    "make_detector",
    "analysis_row",
    "format_row",
    "run_texts",
    "run_calibrate",
    "make_scanner",
    "scan_row",
    "format_scan",
    "run_scan",
    "main",
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    if not (sys.argv[1:] if argv is None else argv):
        parser.print_help(sys.stderr)
        return EXIT_ERROR
    args = parser.parse_args(argv)
    # Write UTF-8 regardless of locale and "\n" regardless of platform;
    # unencodable text such as lone surrogates is backslash-escaped
    # instead of raising.
    writer = open_stdout(errors="backslashreplace", line_buffering=True)
    out: Any = sys.stdout if writer is None else writer
    try:
        if args.command == "calibrate":
            return run_calibrate(args, out)
        if args.command in ("scan", "redact"):
            return run_scan(args, out, sys.stderr)
        return run_texts(args, out, sys.stderr)
    except CliError as error:
        sys.stderr.write(f"pygarble: {error}\n")
        return EXIT_ERROR
    except BrokenPipeError:
        # The reader went away (e.g. `| head`). Point stdout at devnull so
        # the interpreter's final flush cannot raise again.
        silence_stdout()
        return EXIT_OK
    finally:
        if writer is None:
            try:
                out.flush()
            except BrokenPipeError:
                silence_stdout()
        release_stdout(writer)
