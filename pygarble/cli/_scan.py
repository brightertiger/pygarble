"""The scan and redact commands."""

import argparse
import json
from typing import Any, Dict

from ._io import (
    EXIT_ERROR,
    EXIT_GARBLED,
    EXIT_OK,
    CliError,
    escape_text,
    load_allowlist,
    numbered_inputs,
    parse_field_line,
    split_names,
)


def make_scanner(args: argparse.Namespace) -> Any:
    from ..scanner import DEFAULT_CATEGORIES, Scanner

    categories = split_names(args.categories, "--categories")
    kinds = split_names(args.kinds, "--kinds")
    exclude = split_names(
        args.exclude_kinds, "--exclude-kinds", allow_empty=True
    )
    locales = split_names(args.locales, "--locales")
    allowlist = load_allowlist(args.allowlist) if args.allowlist else None
    try:
        if args.command == "redact" and args.mode == "placeholder":
            from ..redaction import validate_placeholder

            # Up front, so a bad template fails even on empty input.
            validate_placeholder(args.placeholder)
        return Scanner(
            DEFAULT_CATEGORIES if categories is None else categories,
            min_confidence=args.min_confidence,
            kinds=kinds,
            exclude_kinds=exclude or (),
            locales=("us", "uk", "in") if locales is None else locales,
            profile=args.profile,
            threshold=args.threshold,
            allowlist=allowlist,
        )
    except ValueError as error:
        raise CliError(str(error))


def scan_row(text: str, report: Any, show: bool) -> Dict[str, Any]:
    findings = []
    for finding in report.findings:
        row = finding.to_dict()
        if show:
            row["match"] = text[finding.start : finding.end]
        findings.append(row)
    return {"flagged": report.flagged, "findings": findings}


def format_scan(
    fmt: str, text: str, report: Any, show: bool, min_confidence: float
) -> str:
    if fmt == "jsonl":
        row: Dict[str, Any] = {"text": text}
        row.update(scan_row(text, report, show))
        return json.dumps(row, ensure_ascii=False)
    # Text and TSV rows list only the findings that count towards flagged,
    # so a clean row never names a kind; JSONL keeps every finding.
    shown = [
        f
        for f in report.findings
        if f.confidence >= min_confidence or f.category == "gibberish"
    ]
    kinds = ",".join(sorted({f.kind for f in shown}))
    text = escape_text(text)
    if fmt == "text":
        label = "flagged" if report.flagged else "clean"
        return f"{label}\t{kinds}\t{text}"
    return f"{int(report.flagged)}\t{len(shown)}\t{kinds}\t{text}"


def run_scan(args: argparse.Namespace, out: Any, err: Any) -> int:
    scanner = make_scanner(args)
    redacting = args.command == "redact"
    any_flagged = False
    had_error = False

    def redact_line(value: str) -> str:
        try:
            redaction = scanner.redact(
                value,
                mode=args.mode,
                placeholder=args.placeholder,
                mask_char=args.mask_char,
            )
        except ValueError as error:
            raise CliError(str(error))
        return str(redaction.text)

    for number, line in numbered_inputs(args):
        if args.field is None:
            if redacting:
                out.write(redact_line(line) + "\n")
                continue
            report = scanner.scan(line)
            any_flagged = any_flagged or report.flagged
            out.write(
                format_scan(
                    args.format,
                    line,
                    report,
                    args.show_matches,
                    scanner.min_confidence,
                )
                + "\n"
            )
            continue
        obj, problem = parse_field_line(line, args.field)
        if problem is not None:
            err.write(f"line {number}: {problem}\n")
            had_error = True
            continue
        value = obj[args.field]
        if redacting:
            obj[args.field] = redact_line(value)
        else:
            report = scanner.scan(value)
            any_flagged = any_flagged or report.flagged
            obj["pygarble"] = scan_row(value, report, args.show_matches)
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    if had_error:
        return EXIT_ERROR
    if not redacting and any_flagged:
        return EXIT_GARBLED
    return EXIT_OK
