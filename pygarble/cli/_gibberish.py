"""The gibberish commands: check, score, analyze and calibrate."""

import argparse
import json
from dataclasses import asdict
from typing import Any, Dict, Iterable

from ._io import (
    EXIT_ERROR,
    EXIT_GARBLED,
    EXIT_OK,
    CliError,
    escape_text,
    field_problem,
    iter_lines,
    load_allowlist,
)


def make_detector(args: argparse.Namespace) -> Any:
    from .. import EnsembleDetector, GarbleDetector
    from ..gibberish.registry import LEARNED

    allowlist = load_allowlist(args.allowlist) if args.allowlist else None
    options = {}
    if args.model is not None:
        if args.strategy not in {s.value for s in LEARNED}:
            names = ", ".join(sorted(s.value for s in LEARNED))
            raise CliError(f"--model needs --strategy {names}")
        options["model"] = args.model
    try:
        if args.strategy:
            detector = GarbleDetector(
                args.strategy,
                threshold=args.threshold,
                allowlist=allowlist,
                strategy_kwargs=options,
            )
            # Learned models load (or download) now, so a load failure is
            # reported like any usage error instead of mid-stream.
            load = getattr(detector._strategy_instance, "load", None)
            if load is not None:
                load()
            return detector
        return EnsembleDetector(
            threshold=args.threshold,
            profile=args.profile or "english",
            allowlist=allowlist,
        )
    except (ValueError, ImportError, OSError) as error:
        raise CliError(str(error))


def analysis_row(text: str, analysis: Any) -> Dict[str, Any]:
    return {
        "text": text,
        "garbled": analysis.garbled,
        "score": analysis.score,
        "status": analysis.status,
        "profile": analysis.profile,
        "spans": [asdict(span) for span in analysis.spans],
        "signals": [
            {
                "strategy": s.strategy,
                "score": s.score,
                "applicable": s.applicable,
                "reason": s.reason,
            }
            for s in analysis.signals
        ],
    }


def format_row(command: str, fmt: str, text: str, analysis: Any) -> str:
    if fmt == "jsonl":
        return json.dumps(analysis_row(text, analysis), ensure_ascii=False)
    text = escape_text(text)
    if fmt == "tsv":
        return "\t".join(
            [
                "1" if analysis.garbled else "0",
                f"{analysis.score:.4f}",
                analysis.status,
                text,
            ]
        )
    if command == "score":
        return f"{analysis.score:.4f}\t{text}"
    label = (
        "garbled"
        if analysis.garbled
        else (
            "insufficient"
            if analysis.status == "insufficient_evidence"
            else "clean"
        )
    )
    return f"{label}\t{text}"


def run_texts(args: argparse.Namespace, out: Any, err: Any) -> int:
    if args.text is not None and args.inputs:
        raise CliError("use either -t/--text or input files, not both")
    if args.field is not None and args.format not in (None, "jsonl"):
        raise CliError(
            f"--field always prints JSONL; drop --format {args.format}"
        )
    fmt = args.format or ("jsonl" if args.command == "analyze" else "text")
    detector = make_detector(args)
    any_garbled = False
    had_error = False
    lines: Iterable[str] = (
        args.text if args.text is not None else iter_lines(args.inputs)
    )
    for number, line in enumerate(lines, 1):
        if args.field is None:
            analysis = detector.analyze(line)
            any_garbled = any_garbled or analysis.garbled
            out.write(format_row(args.command, fmt, line, analysis) + "\n")
            continue
        try:
            obj = json.loads(line)
            problem = field_problem(obj, args.field)
        except ValueError as error:
            problem = f"invalid JSON: {error}"
        except RecursionError:
            problem = "JSON is nested too deeply"
        if problem is not None:
            err.write(f"line {number}: {problem}\n")
            had_error = True
            continue
        value = obj[args.field]
        analysis = detector.analyze(value)
        any_garbled = any_garbled or analysis.garbled
        obj["pygarble"] = analysis_row(value, analysis)
        del obj["pygarble"]["text"]
        try:
            row = json.dumps(obj, ensure_ascii=False)
        except RecursionError:
            err.write(f"line {number}: JSON is nested too deeply\n")
            had_error = True
            continue
        out.write(row + "\n")
    if had_error:
        return EXIT_ERROR
    if args.command == "check" and any_garbled:
        return EXIT_GARBLED
    return EXIT_OK


def run_calibrate(args: argparse.Namespace, out: Any) -> int:
    from ..gibberish.calibration import calibrate

    objective = args.objective
    if objective is None:
        objective = "max_fpr" if args.max_fpr is not None else "f1"
    elif objective == "f1" and args.max_fpr is not None:
        raise CliError("--max-fpr requires --objective max_fpr")
    detector = make_detector(args)
    garbled = [line for line in iter_lines([args.garbled]) if line.strip()]
    clean = [line for line in iter_lines([args.clean]) if line.strip()]
    try:
        report = calibrate(
            detector,
            garbled,
            clean,
            objective=objective,
            max_false_positive_rate=args.max_fpr,
        )
    except ValueError as error:
        raise CliError(str(error))
    if args.format == "jsonl":
        out.write(json.dumps(asdict(report)) + "\n")
        return EXIT_OK
    out.write(f"objective: {report.objective}\n")
    if report.max_false_positive_rate is not None:
        out.write(f"max fpr: {report.max_false_positive_rate}\n")
    out.write("threshold\tprecision\trecall\tf1\tfpr\n")
    for p in report.points:
        out.write(
            f"{p.threshold:.4f}\t{p.precision:.3f}\t{p.recall:.3f}\t"
            f"{p.f1:.3f}\t{p.false_positive_rate:.3f}\n"
        )
    r = report.recommended
    out.write(
        f"recommended threshold: {r.threshold:.4f} "
        f"(f1={r.f1:.3f}, fpr={r.false_positive_rate:.3f})\n"
    )
    return EXIT_OK
