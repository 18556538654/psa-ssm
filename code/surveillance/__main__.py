from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from .cohort_reference import compare_cohort
from .comparisons import contrast
from .descriptive import describe
from .fitting import write_json
from .ledger_io import combine_ledgers
from .record_quality import quality_report
from .records import read_cohort
from .retrospective import (
    log_analysis,
    paired_analysis,
    policy_analysis,
    reader_analysis,
    reference_analysis,
)
from .settings import profile
from .studies import fit_study, traditional_study


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="surveillance")
    commands = parser.add_subparsers(dest="action", required=True)
    merge = commands.add_parser(
        "pair", help="Align model assessments on shared landmarks"
    )
    merge.add_argument("output", type=Path)
    merge.add_argument("ledgers", type=Path, nargs="+")
    archive = commands.add_parser(
        "archive", help="Analyse retrospective research tables"
    )
    tables = archive.add_subparsers(dest="table", required=True)
    for name in ("paired", "intervals", "policy", "logs", "readers"):
        routine = tables.add_parser(name)
        routine.add_argument("tables", type=Path)
        routine.add_argument("output", type=Path)
        if name == "paired":
            routine.add_argument("--model", required=True)
            routine.add_argument("--horizon", type=float, default=24)
            routine.add_argument("--draws", type=int, default=1000)
            routine.add_argument("--seed", type=int, default=314)
        if name == "intervals":
            routine.add_argument("--level", type=float, default=0.90)
        if name in ("policy", "logs"):
            routine.add_argument("--threshold", type=float, default=0.20)
        if name == "logs":
            routine.add_argument("--switch-day", type=float, required=True)
    for name in ("describe", "study", "traditional", "contrast"):
        command = commands.add_parser(name)
        command.add_argument("cohort", type=Path)
        command.add_argument("output", type=Path)
        if name == "contrast":
            command.add_argument("name")
        if name == "describe":
            command.add_argument("--paper-cohort", choices=("internal", "external"))
        if name in ("study", "contrast"):
            command.add_argument(
                "--pretraining-cohort",
                type=Path,
                help="Read pretraining courses from paired research tables",
            )
        if name == "study":
            command.add_argument("--external", type=Path)
        if name != "describe":
            command.add_argument(
                "--profile", type=Path, default=Path("design/annual_landmarks.yaml")
            )
            command.add_argument("--set", dest="overrides", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments().parse_args(argv)
    if args.action == "pair":
        combine_ledgers(args.ledgers, args.output)
        return
    if args.action == "archive":
        if args.table == "paired":
            result = paired_analysis(
                args.tables, args.model, args.horizon, args.draws, args.seed
            )
        elif args.table == "intervals":
            result = reference_analysis(args.tables, args.level)
        elif args.table == "policy":
            result = policy_analysis(args.tables, args.threshold)
        elif args.table == "logs":
            result = log_analysis(args.tables, args.switch_day, args.threshold)
        else:
            result = reader_analysis(args.tables)
        write_json(args.output, result)
        return
    cohort = read_cohort(args.cohort)
    if args.action == "describe":
        summary: dict[str, object] = {
            "cohort": describe(cohort),
            "quality": quality_report(cohort),
        }
        if args.paper_cohort:
            summary["paper_reference"] = compare_cohort(cohort, args.paper_cohort)
        write_json(args.output, summary)
        return
    config = profile(args.profile, args.overrides)
    supplied = (
        read_cohort(args.pretraining_cohort)
        if getattr(args, "pretraining_cohort", None)
        else None
    )
    if args.action == "contrast":
        result = contrast(args.name, cohort, config, args.output, pretraining=supplied)
        if "rank" not in result:
            write_json(args.output / "comparison.json", result)
    elif args.action == "traditional":
        write_json(args.output, traditional_study(cohort, config))
    else:
        external = read_cohort(args.external) if args.external else []
        fit_study(cohort, config, args.output, external, pretraining=supplied)
    logging.getLogger(__name__).info("Analysis complete")


if __name__ == "__main__":
    main()
