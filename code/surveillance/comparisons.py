from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .records import Course
from .settings import Settings
from .studies import fit_study
from .transport import geographic_folds, period_folds, sensitivity_course


def contrast(
    name: str,
    courses: Sequence[Course],
    config: Settings,
    output: Path,
    *,
    pretraining: Sequence[Course] | None = None,
) -> dict[str, Any]:
    e = config.engineering
    p = config.protocol
    settings = replace(config, engineering=replace(e), protocol=replace(p))
    if name in ("site_transport", "region_transport", "period_transport"):
        if name == "period_transport":
            cutoff = float(np.median([c.person.entry_month for c in courses]))
            folds = list(period_folds(courses, cutoff))
        else:
            folds = geographic_folds(courses, by_site=name == "site_transport")
        comparisons: dict[str, Any] = {}
        for i, fold in enumerate(folds):
            summary = fit_study(
                fold.source,
                config,
                output / f"fold_{i}",
                fold.target,
                pretraining=pretraining,
            )
            if "rank" in summary:
                comparisons["rank"] = summary["rank"]
            else:
                comparisons[fold.name] = summary["evaluations"]["external"]
        return comparisons
    cohort = list(courses)
    if name == "scheduling_intensity":
        settings.engineering.schedule_diagnostic = True
    elif name == "grade_one_entry":
        cohort = [c for c in cohort if c.person.entry_grade == 1]
    elif name == "complete_entry":
        cohort = [
            c
            for c in cohort
            if c.person.age is not None and c.visits[0].psa is not None
        ]
        settings.protocol.imputations = 1
    elif name in ("censor_treatment", "truncate_36"):
        cohort = [
            sensitivity_course(
                c, 36 if name == "truncate_36" else None, name == "censor_treatment"
            )
            for c in cohort
        ]
    elif name == "interval_censoring":
        settings.engineering.interval_events = True
    elif name == "large_transformer":
        settings.engineering.model = "transformer"
        settings.engineering.width *= 2
        settings.engineering.depth *= 2
        settings.engineering.pretrain_epochs = 0
        settings.protocol.labelled = 1
    elif name in ("lstm", "transformer", "gated_linear", "grud"):
        settings.engineering.model = name
        settings.engineering.pretrain_epochs = 0
        settings.protocol.labelled = 1
    elif name.startswith("labels_"):
        percent = int(name.removeprefix("labels_"))
        if percent not in (5, 15, 25, 100):
            raise ValueError("unlisted label-budget contrast")
        settings.protocol.labelled = percent / 100
    else:
        settings.engineering.ablation = name
    settings.validate()
    return fit_study(cohort, settings, output, pretraining=pretraining)
