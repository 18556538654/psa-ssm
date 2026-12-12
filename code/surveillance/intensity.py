from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.special import expit

from .calibration import logistic_fit
from .discrimination import mid_placement
from .records import Course
from .trajectory import Matrix


def intensity(course: Course) -> float:
    followup = course.person.end_month / 12
    return sum(v.month > 0 for v in course.visits) / followup


@dataclass(frozen=True)
class Quartiles:
    cuts: tuple[float, float, float]

    @classmethod
    def fit(cls, courses: Sequence[Course]) -> Quartiles:
        if len(courses) < 4:
            raise ValueError("insufficient subjects to estimate quartiles")
        cuts = np.quantile([intensity(course) for course in courses], [0.25, 0.5, 0.75])
        return cls((float(cuts[0]), float(cuts[1]), float(cuts[2])))

    def index(self, course: Course) -> int:
        return int(np.searchsorted(self.cuts, intensity(course), side="left"))


@dataclass(frozen=True)
class StratumMean:
    quartile: int
    people: int
    average_risk: float
    average_reference: float | None
    biopsy_rate: float


def gradient(
    courses: Sequence[Course],
    risks: Mapping[int, float],
    cutpoints: Quartiles,
    reference: Mapping[int, float] | None = None,
) -> list[StratumMean]:
    results = []
    for q in range(4):
        group = [c for c in courses if cutpoints.index(c) == q]
        if not group:
            continue
        keys = [c.person.key for c in group]
        years = sum(c.person.end_month for c in group) / 12
        biopsies = sum(v.has_biopsy for c in group for v in c.visits if v.month > 0)
        probabilities = np.array([risks[i] for i in keys])
        if not np.all((0 <= probabilities) & (probabilities <= 1)):
            raise ValueError("invalid subject risk")
        truth = (
            float(np.mean([reference[i] for i in keys]))
            if reference is not None
            else None
        )
        results.append(
            StratumMean(
                q + 1,
                len(keys),
                float(probabilities.mean()),
                truth,
                100 * biopsies / years,
            )
        )
    return results


def adjusted_intensity_odds(
    courses: Sequence[Course],
    risks: Mapping[int, float],
    quartiles: Quartiles,
    ages: Mapping[int, float],
) -> float:
    design = []
    scores = []
    for c in courses:
        baseline_psa = c.visits[0].psa
        if baseline_psa is None:
            continue
        design.append(
            [
                1.0,
                quartiles.index(c),
                c.person.entry_grade,
                (ages[c.person.key] - 65) / 10,
                np.log(baseline_psa),
            ]
        )
        scores.append(risks[c.person.key])
    if not scores or min(scores) < 0 or max(scores) > 1:
        raise ValueError("invalid or empty risk vector")
    x = np.array(design)
    p = np.asarray(scores)
    dummy = np.r_[np.ones(len(p)), np.zeros(len(p))]
    beta = logistic_fit(np.vstack((x, x)), dummy, np.r_[p, 1 - p], ridge=1e-6)
    return float(np.exp(beta[1]))


@dataclass(frozen=True)
class ScheduleProbe:
    coefficients: Matrix
    center: Matrix
    scale: Matrix
    training_ids: frozenset[int]

    @classmethod
    def fit(
        cls, states: Matrix, groups: Sequence[int], keys: Sequence[int]
    ) -> ScheduleProbe:
        labels = np.asarray(groups)
        if states.ndim != 2 or len(states) != len(labels) or len(keys) != len(labels):
            raise ValueError("misaligned schedule probe inputs")
        if len(set(keys)) != len(keys) or set(labels) != {0, 1, 2, 3}:
            raise ValueError("one state per participant and four quartiles required")
        center, scale = states.mean(0), states.std(0)
        scale[scale < 1e-8] = 1
        x = np.column_stack((np.ones(len(labels)), (states - center) / scale))
        weights = np.ones(len(x))
        beta = np.stack(
            [
                logistic_fit(x, (labels == i).astype(float), weights, ridge=1)
                for i in range(4)
            ]
        )
        return cls(beta, center, scale, frozenset(keys))

    def macro_auc(
        self, states: Matrix, groups: Sequence[int], keys: Sequence[int]
    ) -> float:
        if self.training_ids.intersection(keys):
            raise ValueError("schedule probe evaluation overlaps fitting")
        labels = np.asarray(groups)
        if (
            states.ndim != 2
            or states.shape != (len(groups), len(self.center))
            or len(keys) != len(groups)
        ):
            raise ValueError("misaligned probe assessment")
        if set(labels) != {0, 1, 2, 3}:
            raise ValueError("all four quartiles required for macro AUC")
        x = np.column_stack((np.ones(len(states)), (states - self.center) / self.scale))
        scores = expit(x @ self.coefficients.T)
        aucs = []
        for i in range(4):
            pos = labels == i
            aucs.append(mid_placement(scores[pos, i], scores[~pos, i]).mean())
        return float(np.mean(aucs))
