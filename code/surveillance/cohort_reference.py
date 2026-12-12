from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .descriptive import cohort_characteristics
from .records import Course

Population = Literal["internal", "external"]


@dataclass(frozen=True)
class PublishedCohort:
    pages: str
    totals: dict[str, int]


INTERNAL = PublishedCohort(
    "Results pp. 3–4, Table 1",
    {
        "men": 6214,
        "sites": 4,
        "regions": 2,
        "visits": 58740,
        "years": 31462,
        "biopsies": 14206,
        "upgrades": 1842,
        "grade_three_plus": 646,
        "treatments": 1104,
        "grade_one": 5132,
        "baseline_image": 4918,
        "psa_tests": 51208,
        "images": 13906,
    },
)

EXTERNAL = PublishedCohort(
    "Results p. 7 and Table 3",
    {
        "men": 1806,
        "sites": 2,
        "regions": 1,
        "visits": 12940,
        "years": 8940,
        "biopsies": 4102,
        "upgrades": 512,
    },
)


def compare_cohort(
    courses: Sequence[Course], population: Population
) -> dict[str, object]:
    reference = {"internal": INTERNAL, "external": EXTERNAL}[population]
    summary = cohort_characteristics(courses)
    observed: dict[str, int | float] = {
        "sites": len({c.person.site for c in courses}),
        "regions": len({c.person.region for c in courses}),
    }
    for key in reference.totals:
        if key not in observed:
            observed[key] = getattr(summary, key)
    return {
        "population": population,
        "source": reference.pages,
        "measures": {
            key: {
                "published": expected,
                "observed": observed[key],
                "difference": observed[key] - expected,
            }
            for key, expected in reference.totals.items()
        },
    }
