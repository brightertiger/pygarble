"""Command-line interface: check, score, analyze and calibrate.

The commands live in private modules by responsibility: _io (input
reading, escaping, exit codes), _stdout (UTF-8 data output), _parser (the
argument parser) and _gibberish (the commands). Every name below stays
importable from pygarble.cli.
"""

import sys
import traceback
from typing import Any, List, Optional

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
from ._stdout import (
    DataWriter,
    StdoutError,
    open_stdout,
    release_stdout,
    silence_stdout,
)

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
    "main",
]


def _complain(message: str) -> None:
    """Write to stderr, which may itself be closed."""
    try:
        sys.stderr.write(message)
    except (AttributeError, OSError, ValueError):
        pass


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    if not (sys.argv[1:] if argv is None else argv):
        parser.print_help(sys.stderr)
        return EXIT_ERROR
    args = parser.parse_args(argv)
    writer: Optional[DataWriter] = None
    try:
        writer = open_stdout()
        out: Any = sys.stdout if writer is None else writer
        if args.command == "calibrate":
            code = run_calibrate(args, out)
        else:
            code = run_texts(args, out, sys.stderr)
        out.flush()
        return code
    except CliError as error:
        _complain(f"pygarble: {error}\n")
        return EXIT_ERROR
    except BrokenPipeError:
        # The reader went away (e.g. `| head`). Point stdout at devnull so
        # the interpreter's final flush cannot raise again.
        silence_stdout()
        return EXIT_OK
    except StdoutError:
        # Output failed (disk full, stdout closed); the same goes for the
        # interpreter's final flush unless stdout points at devnull.
        silence_stdout()
        _complain("pygarble: cannot write output\n")
        return EXIT_ERROR
    except Exception:
        # Python would exit with 1, which means "flagged" here.
        _complain(f"pygarble: unexpected error\n{traceback.format_exc()}")
        return EXIT_ERROR
    finally:
        release_stdout(writer)
