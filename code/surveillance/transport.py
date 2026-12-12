from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

from .discrimination import Bootstrap, cluster_interval, curve
from .followup import Censoring, Followup, HorizonSample, probability, vector
from .intensity import Quartiles
from .partitions import transport
from .records import Course, End, Person
from .trajectory import Matrix


@dataclass(frozen=True)
class Heterogeneity:
    q: float
    degrees: int
    i_squared: float
    p_value: float


def heterogeneity(estimate: ArrayLike, se: ArrayLike) -> Heterogeneity:
    y = vector(estimate)
    sd = vector(se, positive=True)
    if len(y) < 2 or y.shape != sd.shape:
        raise ValueError("independent site estimates and standard errors required")
    weight = sd**-2
    mean = np.average(y, weights=weight)
    q = float(weight @ ((y - mean) ** 2))
    degrees = len(y) - 1
    proportion = max(0, 1 - degrees / q) if q else 0.0
    return Heterogeneity(q, degrees, proportion, float(chi2.sf(q, degrees)))


@dataclass(frozen=True)
class Fold:
    source: tuple[Course, ...]
    target: tuple[Course, ...]
    name: str


def geographic_folds(cohort: Sequence[Course], by_site: bool = True) -> list[Fold]:
    def group(course: Course) -> str:
        return course.person.site if by_site else course.person.region

    folds = []
    for label in sorted({group(c) for c in cohort}):
        train, test = transport(cohort, group, label)
        folds.append(Fold(train, test, label))
    return folds


def period_folds(cohort: Sequence[Course], cutoff: float) -> tuple[Fold, Fold]:
    early = tuple(c for c in cohort if c.person.entry_month < cutoff)
    late = tuple(c for c in cohort if c.person.entry_month >= cutoff)
    if not early or not late:
        raise ValueError("accrual cutoff must separate nonempty periods")
    return Fold(early, late, "forward"), Fold(late, early, "backward")


def subgroup_keys(
    cohort: Sequence[Course], quartiles: Quartiles
) -> dict[str, frozenset[int]]:
    tests: dict[str, Callable[[Course], bool]] = {
        "age_lt65": lambda c: c.person.age is not None and c.person.age < 65,
        "age_ge65": lambda c: c.person.age is not None and c.person.age >= 65,
        "psa_lt6": lambda c: c.visits[0].psa is not None and c.visits[0].psa < 6,
        "psa_ge6": lambda c: c.visits[0].psa is not None and c.visits[0].psa >= 6,
        "grade_1": lambda c: c.person.entry_grade == 1,
        "grade_2": lambda c: c.person.entry_grade == 2,
        "entry_image": lambda c: c.visits[0].has_image,
        "entry_no_image": lambda c: not c.visits[0].has_image,
        "less_intensive": lambda c: quartiles.index(c) < 2,
        "more_intensive": lambda c: quartiles.index(c) >= 2,
    }
    result = {
        label: frozenset(c.person.key for c in cohort if test(c))
        for label, test in tests.items()
    }
    for c in cohort:
        region = f"region_{c.person.region}"
        if region not in result:
            result[region] = frozenset(
                p.person.key for p in cohort if p.person.region == c.person.region
            )
    return result


def sensitivity_course(
    course: Course, truncated: float | None, censor_treatment: bool
) -> Course:
    p = course.person
    if truncated is not None and truncated <= 0:
        raise ValueError("positive follow-up truncation required")
    stop = min(p.end_month, truncated) if truncated is not None else p.end_month
    cause = (
        End.CENSORED
        if stop < p.end_month or (censor_treatment and p.end == End.TREATMENT)
        else p.end
    )
    visits = tuple(v for v in course.visits if v.month <= stop)
    person = Person(
        p.key, p.site, p.region, p.entry_month, p.age, p.entry_grade, stop, cause
    )
    return Course(person, visits)


def paired_auc_interval(
    rows: Followup,
    first: Matrix,
    second: Matrix,
    censor: Censoring,
    horizon: float,
    seed: int,
    draws: int,
) -> Bootstrap:
    a, b = probability(first), probability(second)
    if len(a) != len(rows.time) or len(b) != len(a):
        raise ValueError("paired scores must align with landmarks")

    def statistic(index: NDArray[np.int64]) -> float:
        sample = HorizonSample.at(rows.take(index), horizon, censor)
        known = sample.weight > 0
        if np.unique(sample.outcome[known]).size < 2:
            return np.nan
        return curve(sample, a[index]).auc - curve(sample, b[index]).auc

    return cluster_interval(rows.subject, statistic, seed, draws)
