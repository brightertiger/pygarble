"""Document-oriented screening CLI with findings-only output by default."""

import argparse
import io
import json
import sys
from typing import Any, Dict, List, Optional, Sequence, TextIO

from .._stdio import (
    DataWriter,
    StdoutError,
    open_stdout,
    release_stdout,
    silence_stdout,
)
from .base import BackendError
from .scanner import CATEGORIES, Scanner


class _TooLarge(ValueError):
    """The document is longer than --max-input-length."""


class _Unreadable(Exception):
    """An input file could not be opened or read."""


def _csv(value: str) -> List[str]:
    names = [name.strip() for name in value.split(",")]
    if not all(names):
        raise ValueError("name lists must not contain empty entries")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pygarble-screen",
        description="Local secrets, PII and profanity screening of documents.",
    )
    from .. import __version__

    parser.add_argument(
        "--version",
        action="version",
        version=f"pygarble-screen {__version__}",
    )
    parser.add_argument(
        "command",
        choices=["scan", "redact"],
        help="scan: print findings as JSON; redact: print the redacted text",
    )
    parser.add_argument(
        "inputs", nargs="*", help="UTF-8 files; default: stdin"
    )
    parser.add_argument(
        "--categories",
        default=",".join(CATEGORIES),
        help="comma list of categories to screen (default: all)",
    )
    parser.add_argument(
        "--backends",
        help="comma list of optional backends: "
        "phonenumbers,stdnum,detect-secrets,gitleaks",
    )
    parser.add_argument(
        "--backend-options",
        default="{}",
        help='JSON options, e.g. {"phonenumbers":{"region":"GB"}}',
    )
    parser.add_argument(
        "--no-builtin",
        action="store_true",
        help="disable the built-in rules; rely on --backends only",
    )
    parser.add_argument("--kinds", help="comma list of kinds to keep")
    parser.add_argument("--exclude-kinds", help="comma list of kinds to drop")
    parser.add_argument(
        "--locales",
        default="us,uk,in",
        help="comma list of locales for PII rules (default: us,uk,in)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="lowest finding confidence that counts (default: 0.5)",
    )
    parser.add_argument(
        "--max-input-length",
        type=int,
        default=1_000_000,
        help="longest document in characters (default: 1000000)",
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="scan only: add the document text to each JSON row",
    )
    parser.add_argument(
        "--mode",
        choices=["placeholder", "mask", "partial"],
        default="placeholder",
        help="redact only: how findings are replaced (default: placeholder)",
    )
    return parser


def _read(handle: TextIO, limit: int) -> str:
    text = handle.read(limit + 1)
    if text.startswith("\ufeff"):
        # A UTF-8 byte order mark is not part of the document.
        text = text[1:] + handle.read(1)
    if len(text) > limit:
        raise _TooLarge("document exceeds max_input_length")
    return text


def _scanner(args: argparse.Namespace) -> Scanner:
    options = json.loads(args.backend_options)
    if not isinstance(options, dict) or any(
        not isinstance(value, dict) for value in options.values()
    ):
        raise ValueError("backend-options must map backend names to objects")
    return Scanner(
        categories=_csv(args.categories),
        backends=() if args.backends is None else _csv(args.backends),
        backend_options=options,
        builtin=not args.no_builtin,
        kinds=None if args.kinds is None else _csv(args.kinds),
        exclude_kinds=(
            () if args.exclude_kinds is None else _csv(args.exclude_kinds)
        ),
        locales=_csv(args.locales),
        min_confidence=args.min_confidence,
        max_input_length=args.max_input_length,
    )


def _read_stdin(limit: int) -> str:
    # Strict UTF-8 whatever the console code page, and no newline
    # translation, so a CRLF document keeps its CRLF (Windows stdin would
    # otherwise turn it into LF).
    buffer = getattr(sys.stdin, "buffer", None)
    if buffer is None:
        return _read(sys.stdin, limit)
    wrapper = io.TextIOWrapper(buffer, encoding="utf-8", newline="")
    try:
        return _read(wrapper, limit)
    finally:
        # Detach so collecting the wrapper never closes sys.stdin.
        wrapper.detach()


def _document(source: str, limit: int) -> str:
    if source == "-":
        return _read_stdin(limit)
    try:
        with open(source, encoding="utf-8", newline="") as handle:
            return _read(handle, limit)
    except OSError:
        raise _Unreadable(source) from None


def _run(args: argparse.Namespace, out: TextIO) -> int:
    """Scan or redact each input; 1 if a scanned document is flagged."""
    scanner = _scanner(args)
    flagged = False
    for source in args.inputs or ["-"]:
        text = _document(source, args.max_input_length)
        if args.command == "redact":
            out.write(scanner.redact(text, mode=args.mode).text)
        else:
            report = scanner.scan(text)
            flagged = flagged or report.flagged
            row: Dict[str, Any] = report.to_dict()
            if args.include_text:
                row["text"] = text
            out.write(json.dumps(row, ensure_ascii=True) + "\n")
    # Surface a closed pipe here rather than at interpreter exit.
    out.flush()
    return int(flagged)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_intermixed_args(argv)
    writer: Optional[DataWriter] = None
    try:
        # UTF-8 and the document's own line endings on every platform.
        writer = open_stdout()
        return _run(args, sys.stdout if writer is None else writer)
    except BrokenPipeError:
        # The reader went away (e.g. `| head`); that is not a failed scan.
        # Point stdout at devnull so the final flush cannot raise again.
        silence_stdout()
        return 0
    except StdoutError:
        silence_stdout()
        return _fail("cannot write output")
    except _Unreadable as error:
        return _fail(f"cannot read input file: {error}")
    except _TooLarge:
        return _fail(
            "document is longer than --max-input-length; raise the limit"
        )
    except UnicodeDecodeError:
        return _fail("input is not valid UTF-8")
    except (ValueError, TypeError):
        return _fail(
            "invalid option value; run pygarble-screen --help for the "
            "accepted forms"
        )
    except ImportError:
        return _fail(
            "a required optional dependency or tool is not installed; "
            "see the docs for the matching extra"
        )
    except (OSError, BackendError):
        return _fail("a backend failed to run; check --backends")
    finally:
        release_stdout(writer)


def _fail(message: str) -> int:
    # Messages are fixed strings (plus at most the path the user passed).
    # Dependency exceptions and subprocess output can contain credentials,
    # so they are never echoed to stderr in a log-facing command.
    print(
        f"pygarble-screen: {message} (no clean result is available)",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
