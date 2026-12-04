"""The pygarble argument parser."""

import argparse

_EPILOG = """\
examples:
  pygarble scan -t "mail jane@example.com or call 020 7946 0958"
  pygarble redact notes.txt > notes.redacted.txt
  pygarble check --profile english -t "asdkjh qwpoeiru zmxncb"

Input is UTF-8; invalid UTF-8 is replaced with U+FFFD.
Exit codes: 0 clean, 1 flagged, 2 usage or input error.
"""

_PROFILES_HELP = (
    "ensemble profile: corruption, english, english_extended, "
    "english_fusion, legacy, llm_output, spoofing (default english)"
)

_FORMAT_HELP = (
    "text and tsv print tabs and line breaks inside the text as escapes "
    "(\\t, \\n, \\r, \\x0b, \\u2028, ...); jsonl is lossless"
)


def build_parser() -> argparse.ArgumentParser:
    from .. import __version__

    parser = argparse.ArgumentParser(
        prog="pygarble",
        description=(
            "Screen text for secrets, personal data (PII), profanity and "
            "gibberish. Reads lines from files or stdin."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"pygarble {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    def add_scan_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "inputs",
            nargs="*",
            help="files to read, one text per line; '-' or none = stdin",
        )
        sub.add_argument(
            "-t",
            "--text",
            action="append",
            default=None,
            help="evaluate this text instead of reading inputs (repeatable)",
        )
        sub.add_argument(
            "--field",
            default=None,
            help="read JSON objects and process this field; echo JSONL",
        )
        sub.add_argument(
            "--categories", default=None, help="comma list; default all"
        )
        sub.add_argument("--kinds", default=None, help="comma list of kinds")
        sub.add_argument(
            "--exclude-kinds", default=None, help="comma list of kinds"
        )
        sub.add_argument(
            "--locales", default=None, help="comma list of us,uk,in"
        )
        sub.add_argument("--min-confidence", type=float, default=0.5)
        sub.add_argument("--profile", default="english", help=_PROFILES_HELP)
        sub.add_argument(
            "--threshold", type=float, default=0.5, help="gibberish threshold"
        )
        sub.add_argument(
            "--allowlist", default=None, help="file of words never gibberish"
        )

    scan_parser = subparsers.add_parser(
        "scan", help="find secrets, PII, profanity and gibberish"
    )
    add_scan_common(scan_parser)
    scan_parser.add_argument(
        "--format",
        choices=["text", "tsv", "jsonl"],
        default="text",
        help=_FORMAT_HELP,
    )
    scan_parser.add_argument(
        "--show-matches", action="store_true", help="include matched text"
    )
    redact_parser = subparsers.add_parser("redact", help="print redacted text")
    add_scan_common(redact_parser)
    redact_parser.add_argument(
        "--mode",
        choices=["placeholder", "mask", "partial"],
        default="placeholder",
    )
    redact_parser.add_argument("--placeholder", default="[{KIND}]")
    redact_parser.add_argument("--mask-char", default="*")

    def add_common(sub: argparse.ArgumentParser, default_format: str) -> None:
        sub.add_argument(
            "inputs",
            nargs="*",
            help="files to read, one text per line; '-' or none = stdin",
        )
        sub.add_argument(
            "-t",
            "--text",
            action="append",
            default=None,
            help="evaluate this text instead of reading inputs (repeatable)",
        )
        group = sub.add_mutually_exclusive_group()
        group.add_argument(
            "--profile",
            default=None,
            help=_PROFILES_HELP,
        )
        group.add_argument(
            "--strategy", default=None, help="single strategy name"
        )
        sub.add_argument("--threshold", type=float, default=0.5)
        sub.add_argument(
            "--allowlist", default=None, help="file of words never flagged"
        )
        sub.add_argument(
            "--format",
            choices=["text", "tsv", "jsonl"],
            default=default_format,
            help=_FORMAT_HELP,
        )
        sub.add_argument(
            "--field",
            default=None,
            help="read JSON objects and evaluate this field; echo JSONL",
        )

    add_common(
        subparsers.add_parser("check", help="flag garbled lines"), "text"
    )
    add_common(subparsers.add_parser("score", help="print scores"), "text")
    add_common(
        subparsers.add_parser("analyze", help="print full analyses"), "jsonl"
    )
    cal = subparsers.add_parser("calibrate", help="recommend a threshold")
    cal.add_argument("--garbled", required=True, help="file of garbled lines")
    cal.add_argument("--clean", required=True, help="file of clean lines")
    group = cal.add_mutually_exclusive_group()
    group.add_argument("--profile", default=None, help=_PROFILES_HELP)
    group.add_argument("--strategy", default=None, help="single strategy name")
    cal.add_argument(
        "--allowlist", default=None, help="file of words never flagged"
    )
    cal.add_argument(
        "--objective",
        choices=["f1", "max_fpr"],
        default=None,
        help="f1 (default) or max_fpr (implied by --max-fpr)",
    )
    cal.add_argument(
        "--max-fpr",
        type=float,
        default=None,
        help="highest acceptable false-positive rate",
    )
    cal.add_argument("--format", choices=["text", "jsonl"], default="text")
    cal.set_defaults(threshold=0.5)

    return parser
