"""The pygarble argument parser."""

import argparse

_EPILOG = """\
examples:
  pygarble check -t "asdkjh qwpoeiru zmxncb"
  pygarble score notes.txt
  pygarble analyze --format jsonl -t "Hello world"

Input is UTF-8; invalid UTF-8 is replaced with U+FFFD.
Exit codes: 0 clean, 1 flagged, 2 usage or input error.
"""

_PROFILES_HELP = (
    "ensemble profile: corruption, english, english_extended, "
    "english_fusion, legacy, llm_output, spoofing (default english)"
)

_NEURAL_MODEL_HELP = (
    "with --strategy neural: a registered model name (default minilm) "
    "or a bundle directory"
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
            "Detect garbled text (gibberish). Reads lines from files or "
            "stdin."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"pygarble {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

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
            "--neural-model", default=None, help=_NEURAL_MODEL_HELP
        )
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
    cal.add_argument("--neural-model", default=None, help=_NEURAL_MODEL_HELP)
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
