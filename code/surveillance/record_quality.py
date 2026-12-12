from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Sequence

from .descriptive import Distribution
from .records import Course, End, Order, Visit


@dataclass(frozen=True)
class FieldCount:
    recorded: int
    eligible: int

    @property
    def fraction(self) -> float | None:
        return self.recorded / self.eligible if self.eligible else None

    def export(self) -> dict[str, int | float | None]:
        return {
            "recorded": self.recorded,
            "eligible": self.eligible,
            "fraction": self.fraction,
        }


def recorded_fields(visits: Sequence[Visit]) -> dict[str, FieldCount]:
    names = (
        "psa",
        "volume",
        "cores",
        "involvement",
        "image_score",
        "lesions_ge3",
        "diameter_mm",
        "biopsy_grade",
    )
    return {
        name: FieldCount(sum(getattr(v, name) is not None for v in visits), len(visits))
        for name in names
    }


def order_mix(courses: Sequence[Course]) -> dict[str, int]:
    counts: Counter[Order] = Counter()
    for course in courses:
        for visit in course.visits:
            if visit.month > 0:
                counts.update(visit.orders)
    return {order.value: counts[order] for order in Order}


@dataclass(frozen=True)
class AvailableAtVisit:
    eligible: int
    recent_psa: int
    prior_image: int
    recent_biopsy: int
    image_this_visit: int
    score_this_visit: int
    recent_psa_and_image_history: int


def available_at_visit(courses: Sequence[Course]) -> AvailableAtVisit:
    eligible = antigen = any_image = biopsy = image = image_score = both = 0
    psa_months = 120 / (365.25 / 12)
    for c in courses:
        last_psa = last_image = last_biopsy = None
        for v in c.visits:
            if v.month >= c.person.end_month:
                break
            if v.psa is not None:
                last_psa = v.month
            if v.has_image:
                last_image = v.month
            if v.has_biopsy:
                last_biopsy = v.month
            eligible += 1
            present = last_psa is not None and v.month - last_psa <= psa_months
            history = last_image is not None
            antigen += present
            any_image += history
            image += v.has_image
            image_score += v.image_score is not None
            biopsy += last_biopsy is not None and v.month - last_biopsy <= 36
            both += present and history
    return AvailableAtVisit(
        eligible, antigen, any_image, biopsy, image, image_score, both
    )


@dataclass(frozen=True)
class FollowupFlow:
    enrolled: int
    at_landmark: int
    upgrade_before_horizon: int
    treatment_before_horizon: int
    lost_before_horizon: int
    event_free_to_horizon: int


def landmark_flow(
    courses: Sequence[Course], month: float, horizon: float
) -> FollowupFlow:
    if month < 0 or horizon <= 0:
        raise ValueError("invalid landmark or risk horizon")
    contributing = upgrade = treatment = lost = complete = 0
    for course in courses:
        p = course.person
        if p.end_month <= month:
            continue
        contributing += 1
        stop = month + horizon
        if p.end_month > stop:
            complete += 1
        elif p.end == End.UPGRADE:
            upgrade += 1
        elif p.end == End.TREATMENT:
            treatment += 1
        elif p.end_month == stop:
            complete += 1
        else:
            lost += 1
    return FollowupFlow(len(courses), contributing, upgrade, treatment, lost, complete)


def individual_rates(courses: Sequence[Course]) -> dict[str, Distribution]:
    psa_rates, mri_rates, biopsy_rates = [], [], []
    for c in courses:
        years = c.person.end_month / 12
        followup = [v for v in c.visits if v.month > 0]
        psa_rates.append(sum(v.psa is not None for v in followup) / years)
        mri_rates.append(sum(v.has_image for v in followup) / years)
        biopsy_rates.append(sum(v.has_biopsy for v in followup) / years)
    return {
        "psa": Distribution.describe(psa_rates),
        "image": Distribution.describe(mri_rates),
        "biopsy": Distribution.describe(biopsy_rates),
    }


def quality_report(courses: Sequence[Course]) -> dict[str, object]:
    visits = [v for c in courses for v in c.visits]
    return {
        "structured_fields_all_visits": {
            k: v.export() for k, v in recorded_fields(visits).items()
        },
        "entry_age": FieldCount(
            sum(c.person.age is not None for c in courses), len(courses)
        ).export(),
        "surveillance_orders": order_mix(courses),
        "availability_before_endpoint": asdict(available_at_visit(courses)),
        "tests_per_person_year": {
            k: asdict(v) for k, v in individual_rates(courses).items()
        },
        "landmark_flow_24mo": {
            str(t): asdict(landmark_flow(courses, t, 24)) for t in (0, 12, 24, 36, 60)
        },
    }
