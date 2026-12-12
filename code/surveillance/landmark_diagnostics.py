from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .descriptive import Distribution
from .followup import Censoring, Followup, HorizonSample, probability
from .records import Course, End
from .trajectory import Landmark, Matrix


@dataclass(frozen=True)
class ThresholdAssessment:
    threshold: float
    visits: int
    flagged: int
    true_positive_mass: float
    false_positive_mass: float
    false_negative_mass: float
    true_negative_mass: float

    def statistics(self) -> dict[str, float | int | None]:
        tp = self.true_positive_mass
        fp = self.false_positive_mass
        fn = self.false_negative_mass
        tn = self.true_negative_mass
        return {
            "threshold": self.threshold,
            "visits": self.visits,
            "flagged": self.flagged,
            "flag_fraction": self.flagged / self.visits,
            "ipcw_sensitivity": tp / (tp + fn) if tp + fn else None,
            "ipcw_specificity": tn / (tn + fp) if tn + fp else None,
            "ipcw_positive_predictive_value": tp / (tp + fp) if tp + fp else None,
            "ipcw_negative_predictive_value": tn / (tn + fn) if tn + fn else None,
        }


def threshold_assessment(
    sample: HorizonSample, estimated: ArrayLike, threshold: float
) -> ThresholdAssessment:
    if not 0 < threshold < 1:
        raise ValueError("invalid action threshold")
    p = probability(estimated)
    y, risk, weights = sample.known(p)
    flags = risk >= threshold
    yes = y == 1
    no = ~yes
    return ThresholdAssessment(
        threshold,
        len(p),
        int(np.sum(p >= threshold)),
        float(weights[flags & yes].sum()),
        float(weights[flags & no].sum()),
        float(weights[~flags & yes].sum()),
        float(weights[~flags & no].sum()),
    )


@dataclass(frozen=True)
class EventContrast:
    month: float
    upgrading: Distribution
    treated: Distribution
    censored: Distribution


def event_contrasts(
    rows: Sequence[Landmark], estimated: ArrayLike, months: Sequence[float]
) -> list[EventContrast]:
    p = probability(estimated)
    if len(p) != len(rows):
        raise ValueError("risks and landmark visits do not align")
    contrasts = []
    for month in months:
        strata: dict[int, list[float]] = {int(k): [] for k in End}
        for row, predicted in zip(rows, p):
            if row.month == month:
                strata[row.cause].append(float(predicted))
        contrasts.append(
            EventContrast(
                month,
                Distribution.describe(strata[End.UPGRADE]),
                Distribution.describe(strata[End.TREATMENT]),
                Distribution.describe(strata[End.CENSORED]),
            )
        )
    return contrasts


@dataclass(frozen=True)
class LastAssessment:
    subject: int
    months_before_biopsy: float
    risk: float
    upgraded_grade: int
    below_threshold: bool


def last_before_upgrade(
    courses: Sequence[Course],
    rows: Sequence[Landmark],
    estimated: ArrayLike,
    threshold: float,
) -> list[LastAssessment]:
    risks = probability(estimated)
    if len(rows) != len(risks):
        raise ValueError("risks and landmarks must align")
    lookup: dict[int, tuple[float, float]] = {}
    for r, p in zip(rows, risks):
        current = lookup.get(r.key)
        if current is None or r.month > current[0]:
            lookup[r.key] = (r.month, float(p))
    summaries = []
    for course in courses:
        if course.person.end != End.UPGRADE or course.person.key not in lookup:
            continue
        month, score = lookup[course.person.key]
        grade = course.visits[-1].biopsy_grade
        if grade is None or month >= course.person.end_month:
            raise ValueError("invalid temporal relationship to confirmation")
        summaries.append(
            LastAssessment(
                course.person.key,
                course.person.end_month - month,
                score,
                grade,
                score < threshold,
            )
        )
    return summaries


def misses_by_grade(outcomes: Sequence[LastAssessment]) -> dict[str, object]:
    groups: dict[str, object] = {}
    for name, severe in (("grade_two", False), ("grade_three_plus", True)):
        subset = [o for o in outcomes if (o.upgraded_grade >= 3) == severe]
        low = [o for o in subset if o.below_threshold]
        groups[name] = {
            "confirmed": len(subset),
            "below_threshold_at_last_landmark": len(low),
            "landmark_to_confirmation_months": asdict(
                Distribution.describe([o.months_before_biopsy for o in low])
            ),
        }
    return groups


def incidence_by_period(
    rows: Sequence[Landmark],
    risks: Matrix,
    censor: Censoring,
    horizon: float,
    cutoffs: Sequence[float],
) -> list[dict[str, object]]:
    breaks = np.asarray(cutoffs)
    if not len(breaks) or np.any(np.diff(breaks) <= 0) or breaks[0] < 0:
        raise ValueError("increasing nonnegative surveillance-period cutoffs required")
    follow = Followup.from_landmarks(rows)
    p = probability(risks)
    if p.shape != follow.time.shape:
        raise ValueError("risk and follow-up lengths differ")
    month = np.array([row.month for row in rows])
    output: list[dict[str, object]] = []
    for i, start in enumerate(breaks):
        mask = month >= start
        if i + 1 < len(breaks):
            mask &= month < breaks[i + 1]
        if not np.any(mask):
            continue
        selected = follow.take(mask)
        sample = HorizonSample.at(selected, horizon, censor)
        total_weight = sample.weight.sum()
        outcome = (
            float(sample.outcome @ sample.weight / total_weight)
            if total_weight
            else None
        )
        output.append(
            {
                "start": float(start),
                "end_exclusive": float(breaks[i + 1]) if i + 1 < len(breaks) else None,
                "landmarks": len(selected.time),
                "people": len(np.unique(selected.subject)),
                "average_risk": float(p[mask].mean()),
                "weighted_observed": outcome,
            }
        )
    return output


def paired_trajectories(
    rows: Sequence[Landmark], p: Matrix, early: float, late: float
) -> dict[str, object]:
    if early >= late or len(rows) != len(p):
        raise ValueError("invalid paired landmark contrast")
    starts = {row.key: float(risk) for row, risk in zip(rows, p) if row.month == early}
    stops = {row.key: float(risk) for row, risk in zip(rows, p) if row.month == late}
    keys = sorted(starts.keys() & stops.keys())
    change = [stops[key] - starts[key] for key in keys]
    return {
        "from_month": early,
        "to_month": late,
        "shared_subjects": len(keys),
        "risk_change": asdict(Distribution.describe(change)),
    }
