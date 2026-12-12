from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np

from .followup import Followup, LifeTable
from .records import Course, End, Visit


@dataclass(frozen=True)
class Distribution:
    count: int
    median: float | None
    q1: float | None
    q3: float | None

    @classmethod
    def describe(cls, values: Sequence[float]) -> Distribution:
        if not values:
            return cls(0, None, None, None)
        low, median, high = np.quantile(values, (0.25, 0.5, 0.75))
        return cls(len(values), float(median), float(low), float(high))


@dataclass(frozen=True)
class CohortCharacteristics:
    men: int
    years: float
    age: Distribution
    psa: Distribution
    followup_years: Distribution
    grade_one: int
    baseline_image: int
    visits: int
    psa_tests: int
    images: int
    biopsies: int
    upgrades: int
    grade_three_plus: int
    treatments: int
    biopsy_rate_100py: float


def cohort_characteristics(courses: Sequence[Course]) -> CohortCharacteristics:
    if not courses:
        raise ValueError("empty descriptive cohort")
    age = [c.person.age for c in courses if c.person.age is not None]
    psa = [c.visits[0].psa for c in courses if c.visits[0].psa is not None]
    years = [c.person.end_month / 12 for c in courses]
    visits = [v for c in courses for v in c.visits if v.month > 0]
    biopsies = sum(v.has_biopsy for v in visits)
    upgrades = [c for c in courses if c.person.end == End.UPGRADE]
    return CohortCharacteristics(
        len(courses),
        sum(years),
        Distribution.describe(age),
        Distribution.describe(psa),
        Distribution.describe(years),
        sum(c.person.entry_grade == 1 for c in courses),
        sum(c.visits[0].has_image for c in courses),
        len(visits),
        sum(v.psa is not None for v in visits),
        sum(v.has_image for v in visits),
        biopsies,
        len(upgrades),
        sum((c.visits[-1].biopsy_grade or 0) >= 3 for c in upgrades),
        sum(c.person.end == End.TREATMENT for c in courses),
        biopsies * 100 / sum(years),
    )


def by_group(
    courses: Sequence[Course], group: Callable[[Course], str]
) -> dict[str, list[Course]]:
    result: dict[str, list[Course]] = defaultdict(list)
    for course in courses:
        result[group(course)].append(course)
    return dict(result)


def intertest_gaps(
    courses: Sequence[Course], modality: Callable[[Visit], bool]
) -> Distribution:
    gaps: list[float] = []
    for course in courses:
        times = [v.month for v in course.visits if modality(v)]
        gaps.extend(b - a for a, b in zip(times, times[1:]))
    return Distribution.describe(gaps)


def cumulative_at(
    courses: Sequence[Course], years: Sequence[float]
) -> list[dict[str, float]]:
    followup = Followup.arrays(
        [c.person.key for c in courses],
        [c.person.end_month / 12 for c in courses],
        [c.person.end for c in courses],
    )
    table = LifeTable.fit(followup)
    survivor, upgrade, treatment = table.incidence()
    points = []
    for year in years:
        if year < 0:
            raise ValueError("negative incidence horizon")
        index = int(np.searchsorted(table.times, year, side="right"))
        points.append(
            {
                "year": year,
                "survival": float(np.r_[1, survivor][index]),
                "upgrade": float(np.r_[0, upgrade][index]),
                "treatment": float(np.r_[0, treatment][index]),
            }
        )
    return points


def describe(courses: Sequence[Course]) -> dict[str, object]:
    sites = by_group(courses, lambda c: c.person.site)
    return {
        "pooled": asdict(cohort_characteristics(courses)),
        "by_site": {
            site: asdict(cohort_characteristics(group)) for site, group in sites.items()
        },
        "intertest_months": {
            "psa": asdict(intertest_gaps(courses, lambda v: v.psa is not None)),
            "image": asdict(intertest_gaps(courses, lambda v: v.has_image)),
            "biopsy": asdict(intertest_gaps(courses, lambda v: v.has_biopsy)),
        },
        "cumulative_incidence": cumulative_at(courses, [5, 10]),
    }
