from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from .assessment import measured
from .biopsy_budgets import (
    Opportunity,
    PolicyTrial,
    ReaderDecision,
    Timeline,
    cost_difference,
    reader_policies,
)
from .followup import Censoring, Followup
from .protocol_audit import Confirmed, LoggedVisit, misses, review_drift, window_counts
from .records import number, required, rows
from .risk_tables import (
    PairedTable,
    ReferenceRisk,
    TransportCalibration,
    compare_models,
    independent_delong,
    interval_study,
    predictions,
)


def flag(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError("indicator must be coded 0 or 1")
    return value == "1"


def subject_outcomes(path: Path) -> Followup:
    records = list(rows(path, {"subject", "time", "cause"}))
    return Followup.arrays(
        [int(r["subject"]) for r in records],
        [float(r["time"]) for r in records],
        [int(r["cause"]) for r in records],
    )


def policy_analysis(directory: Path, threshold: float) -> dict[str, Any]:
    timelines = []
    for row in rows(
        directory / "potential_onsets.csv", {f.name for f in fields(Timeline)}
    ):
        timelines.append(
            Timeline(
                int(row["subject"]),
                required(row["end_month"]),
                number(row["onset_month"]),
            )
        )
    opportunities = []
    for row in rows(
        directory / "potential_biopsies.csv", {f.name for f in fields(Opportunity)}
    ):
        opportunities.append(
            Opportunity(
                int(row["subject"]),
                required(row["month"]),
                required(row["risk"]),
                flag(row["protocol"]),
                flag(row["positive_if_sampled"]),
            )
        )
    trial = PolicyTrial.build(timelines, opportunities)
    fixed = trial.fixed()
    thresholded = trial.threshold(threshold)
    level, matched = trial.within_budget(fixed.biopsies)
    detection = trial.at_detection(0.80)
    result: dict[str, Any] = {
        "fixed": asdict(fixed),
        "risk_threshold": asdict(thresholded),
        "budget_limit": fixed.biopsies,
        "selected_budget_threshold": level,
        "achieved_budget": asdict(matched),
        "exact_budget_match": fixed.biopsies == matched.biopsies,
        "target_detection": (
            None
            if detection is None
            else {"threshold": detection[0], "achieved": asdict(detection[1])}
        ),
    }
    cost_file = directory / "procedure_costs.csv"
    if cost_file.is_file():
        assumptions = list(
            rows(
                cost_file,
                {"unit_biopsy", "extra_per_1000py", "complication_probability"},
            )
        )
        if len(assumptions) != 1:
            raise ValueError("one cost assumption set required")
        c = assumptions[0]
        result["resources"] = asdict(
            cost_difference(
                fixed,
                thresholded,
                required(c["unit_biopsy"]),
                required(c["extra_per_1000py"]),
                required(c["complication_probability"]),
            )
        )
    return result


def log_analysis(
    directory: Path, switch_day: float, threshold: float
) -> dict[str, Any]:
    encounters = []
    for r in rows(
        directory / "logged_visits.csv", {f.name for f in fields(LoggedVisit)}
    ):
        encounters.append(
            LoggedVisit(
                int(r["subject"]),
                int(r["encounter"]),
                required(r["day"]),
                number(r["last_psa_day"]),
                flag(r["prior_image"]),
                number(r["risk"]),
                flag(r["already_ordered"]),
                number(r["latency_ms"]),
                number(r["reviewed_day"]),
                number(r["action_day"]),
                flag(r["displayed"]),
            )
        )
    confirmations = []
    for r in rows(directory / "confirmed.csv", {f.name for f in fields(Confirmed)}):
        confirmations.append(
            Confirmed(
                int(r["subject"]),
                required(r["day"]),
                int(r["grade"]),
                number(r["additional_delay_months"]),
            )
        )
    result: dict[str, Any] = {}
    for name, selected in (("silent", False), ("open", True)):
        window = [v for v in encounters if (v.day >= switch_day) == selected]
        result[name] = measured(
            lambda: asdict(window_counts(window, selected, threshold))
        )
    result["misses"] = asdict(misses(confirmations, encounters, threshold))
    reviews = []
    for row in rows(
        directory / "monthly_review.csv", {"month", "distance", "auc_30d", "events_30d"}
    ):
        review = review_drift(
            required(row["distance"]), number(row["auc_30d"]), int(row["events_30d"])
        )
        reviews.append({"month": row["month"], **asdict(review)})
    result["monthly"] = reviews
    return result


def read_reference(path: Path) -> list[ReferenceRisk]:
    observations = []
    for r in rows(path, {f.name for f in fields(ReferenceRisk)}):
        observations.append(
            ReferenceRisk(
                int(r["subject"]),
                required(r["estimated"]),
                required(r["reference"]),
                required(r["scale"]),
            )
        )
    return observations


def read_subjects(path: Path) -> list[int]:
    keys = [int(r["subject"]) for r in rows(path, {"subject"})]
    if len(set(keys)) != len(keys) or not keys:
        raise ValueError("nonempty unique fitting subject keys required")
    return keys


def reference_analysis(directory: Path, level: float) -> dict[str, Any]:
    fit = read_subjects(directory / "fitting_subjects.csv")
    calibration = read_reference(directory / "calibration_risks.csv")
    evaluations = {}
    for group in ("internal", "external", "protocol_window"):
        path = directory / f"{group}_risks.csv"
        if path.is_file():
            evaluations[group] = read_reference(path)
    if not evaluations:
        raise ValueError("supply at least one held-out reference-risk cohort")
    return interval_study(calibration, evaluations, fit, level)


def paired_analysis(
    directory: Path, model: str, horizon: float, draws: int, seed: int
) -> dict[str, Any]:
    table = PairedTable.align(predictions(directory / "model_landmarks.csv"), horizon)
    source = subject_outcomes(directory / "fitting_followup.csv")
    if set(source.subject).intersection(table.survival.subject):
        raise ValueError("evaluation ledger overlaps fitting cohort")
    censor = Censoring.fit(source)
    study = compare_models(table, censor, model, seed, draws)
    for name, result in study["comparisons"].items():
        result["entry_delong"] = measured(
            lambda: independent_delong(table, model, name)
        )
    path = directory / "local_calibration.csv"
    if path.is_file():
        ref = PairedTable.align(predictions(path), horizon)
        if set(ref.survival.subject).intersection(source.subject):
            raise ValueError("local calibration overlaps model fitting")
        calibration = TransportCalibration.fit(ref, censor, model)
        study["external_recalibration"] = calibration.assess(table, censor)
    return study


def reader_analysis(directory: Path) -> dict[str, Any]:
    observations = []
    for r in rows(
        directory / "reader_actions.csv", {f.name for f in fields(ReaderDecision)}
    ):
        observations.append(
            ReaderDecision(
                int(r["subject"]),
                flag(r["observed"]),
                flag(r["model"]),
                flag(r["clinician"]),
            )
        )
    return {
        k: asdict(v) if not isinstance(v, float) else v
        for k, v in reader_policies(observations).items()
    }
