from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .assessment import assessment, measured
from .baseline import build_landmarks, imputation_draws
from .descriptive import Distribution, describe
from .fitting import Parallel, StudyFit, phase, training_fingerprint, write_json
from .followup import Censoring, Followup, HorizonSample
from .imputed_risks import RiskPanel, RiskPool
from .joint import SharedSlope
from .landmark_models import LandmarkLogistic, TimeDependentCox, trigger
from .ledger_io import write_predictions, write_reference
from .partitions import label_budget, split
from .record_quality import quality_report
from .records import Course
from .schedule_study import probe_quartiles
from .settings import Settings
from .trajectory import Matrix, Standardization


def validate_groups(groups: dict[str, Sequence[Course]]) -> None:
    seen: set[int] = set()
    for name, courses in groups.items():
        ids = {c.person.key for c in courses}
        if seen.intersection(ids) or len(ids) != len(courses):
            raise ValueError(f"participant overlap in {name}")
        seen.update(ids)


def fit_study(
    cohort: Sequence[Course],
    config: Settings,
    directory: Path,
    external: Sequence[Course] = (),
    *,
    pretraining: Sequence[Course] | None = None,
) -> dict[str, Any]:
    e, protocol = config.engineering, config.protocol
    torch.set_num_threads(e.threads)
    parts = split(cohort, e.seed, e.later_accrual)
    labels = label_budget(
        parts.development, protocol.labelled, e.calibration_fraction, e.seed + 1
    )
    groups = {"internal": parts.internal, "third_partition": parts.temporal}
    if external:
        groups["external"] = tuple(external)
    validate_groups({"development": parts.development, **groups})
    pretrain: Sequence[Course] = ()
    if pretraining is not None and e.pretrain_epochs and e.ablation != "no_pretraining":
        if not pretraining:
            raise ValueError("supplied pretraining cohort is empty")
        validate_groups(
            {"analysis": cohort, "external": external, "pretraining": pretraining}
        )
        pretrain = pretraining

    scales = Standardization.fit(labels.fit)
    imputations = imputation_draws(labels.fit, protocol.imputations, e.seed + 3)
    parallel = Parallel.connect(e.device)
    pools: dict[str, RiskPool] = {}
    fitting = []
    schedule_reports = []
    for i, draw in enumerate(imputations):
        model = StudyFit(config, scales, parallel, e.seed + 10 + i)
        stages: dict[str, Any] = {}
        folder = directory / f"imputation_{i + 1:02d}"
        parent_data = None
        if pretrain:
            pre = build_landmarks(pretrain, draw, protocol.landmark_months)
            stages["pretraining"] = phase(
                model, pre, e.pretrain_epochs, folder / "pretraining.pt"
            )
            parent_data = training_fingerprint(pre, scales, config)
            model.new_phase()
        train = build_landmarks(labels.fit, draw, protocol.landmark_months)
        stages["labelled"] = phase(
            model, train, e.fit_epochs, folder / "labelled.pt", parent_data=parent_data
        )
        if parallel.rank == 0:
            fitting.append(stages)
            if e.schedule_diagnostic:
                auc = measured(
                    lambda: probe_quartiles(model, labels.fit, parts.internal, draw, 12)
                )
                schedule_reports.append({"macro_auc_four_quartiles": auc})
            for name, courses in groups.items():
                test = build_landmarks(courses, draw, protocol.landmark_months)
                risk, crossing = model.readouts(test, protocol.horizons)
                observed_crossings = crossing[np.isfinite(crossing)]
                stages.setdefault("threshold_crossings", {})[name] = {
                    "landmarks": len(test),
                    "beyond_horizon": int(len(test) - len(observed_crossings)),
                    "months_among_crossings": asdict(
                        Distribution.describe(observed_crossings.tolist())
                    ),
                }
                index = RiskPanel.index(test, protocol.horizons)
                if name not in pools:
                    pools[name] = RiskPool(index)
                pools[name].append(i, index, risk)
        parallel.barrier()
    if parallel.rank != 0:
        return {"rank": parallel.rank}
    base_rows = build_landmarks(labels.fit, imputations[0], protocol.landmark_months)
    reference = Followup.from_landmarks(base_rows)
    write_reference(directory / "fitting_followup.csv", reference)
    evaluations = {}
    for name, courses in groups.items():
        landmarks = build_landmarks(courses, imputations[0], protocol.landmark_months)
        risk = pools[name].combined(len(imputations))
        model_name = (
            f"{e.model}_{e.ablation}_w{e.width}_d{e.depth}_labels{protocol.labelled:g}"
        )
        write_predictions(
            directory / f"{name}_landmarks.csv",
            landmarks,
            risk,
            protocol.horizons,
            model_name,
        )
        evaluations[name] = assessment(
            reference, landmarks, risk, courses, labels.fit, protocol, e.seed + 4
        )
    results = {
        "input": "supplied research tables",
        "settings": asdict(config),
        "population": describe(cohort),
        "record_quality": quality_report(cohort),
        "schedule_contrasts": schedule_reports,
        "variation_across_fits": {
            name: pool.variation() for name, pool in pools.items()
        },
        "labelled_fitting": len(labels.fit),
        "reserved_calibration": len(labels.calibration),
        "unlabelled_development": len(labels.unused),
        "pretraining_subjects": len(pretrain),
        "stages": fitting,
        "evaluations": evaluations,
    }
    write_json(directory / "landmark_analysis.json", results)
    return results


def traditional_study(cohort: Sequence[Course], config: Settings) -> dict[str, Any]:
    e, p = config.engineering, config.protocol
    partition = split(cohort, e.seed, e.later_accrual)
    labels = label_budget(
        partition.development, p.labelled, e.calibration_fraction, e.seed + 1
    )
    fit = labels.fit
    draws = imputation_draws(fit, p.imputations, e.seed + 3)
    draw = draws[0]
    train = build_landmarks(fit, draw, p.landmark_months)
    tests = build_landmarks(partition.internal, draw, p.landmark_months)
    subjects = {c.person.key: c for c in partition.internal}
    scales = Standardization.fit(fit)
    follow = Followup.from_landmarks(train)
    censor = Censoring.fit(follow)

    def assess(scores: Matrix) -> dict[str, Any]:
        return assessment(follow, tests, scores, partition.internal, fit, p, e.seed + 4)

    def landmark_logistic() -> dict[str, Any]:
        pool = RiskPool(RiskPanel.index(tests, p.horizons))
        for i, completed in enumerate(draws):
            fitting_rows = build_landmarks(fit, completed, p.landmark_months)
            assessment_rows = build_landmarks(
                partition.internal, completed, p.landmark_months
            )
            predictions = []
            for h in p.horizons:
                sample = HorizonSample.at(follow, h, censor)
                model = LandmarkLogistic.fit(fitting_rows, scales, sample)
                predictions.append(model.risk(assessment_rows))
            pool.append(
                i,
                RiskPanel.index(assessment_rows, p.horizons),
                np.column_stack(predictions),
            )
        return assess(pool.combined(len(draws)))

    def counting_process() -> dict[str, Any]:
        model = TimeDependentCox.fit(fit, scales)
        scores = np.array([[model.risk(row, h) for h in p.horizons] for row in tests])
        return assess(scores)

    def joint_model() -> dict[str, Any]:
        joint = SharedSlope.fit(fit)
        scores = [
            [joint.risk(subjects[row.key], row.month, h) for h in p.horizons]
            for row in tests
        ]
        return assess(np.asarray(scores))

    binary = np.array([trigger(row) for row in tests], dtype=float)
    return {
        "imputation_draws": len(draws),
        "trigger": measured(
            lambda: assess(np.repeat(binary[:, None], len(p.horizons), axis=1))
        ),
        "landmark_splines": measured(landmark_logistic),
        "time_varying_cox": measured(counting_process),
        "joint_log_psa_weibull": measured(joint_model),
    }
