from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .descriptive import Distribution


@dataclass(frozen=True)
class Opportunity:
    subject: int
    month: float
    risk: float
    protocol: bool
    positive_if_sampled: bool

    def __post_init__(self) -> None:
        if (
            self.subject < 0
            or not np.isfinite(self.month)
            or self.month < 0
            or not 0 <= self.risk <= 1
        ):
            raise ValueError("invalid biopsy opportunity")


@dataclass(frozen=True)
class Timeline:
    subject: int
    end_month: float
    onset_month: float | None

    def __post_init__(self) -> None:
        if not np.isfinite(self.end_month) or self.end_month <= 0:
            raise ValueError("invalid policy follow-up")
        if self.onset_month is not None and not 0 <= self.onset_month <= self.end_month:
            raise ValueError("latent onset outside follow-up")


@dataclass(frozen=True)
class BudgetResult:
    biopsies: int
    positives: int
    events: int
    negatives: int
    years: float
    detection: float | None
    biopsies_per_100py: float
    delay: Distribution


@dataclass(frozen=True)
class PolicyTrial:
    timelines: dict[int, Timeline]
    options: tuple[Opportunity, ...]

    @classmethod
    def build(
        cls, timelines: Sequence[Timeline], visits: Sequence[Opportunity]
    ) -> PolicyTrial:
        people = {t.subject: t for t in timelines}
        if not timelines or len(people) != len(timelines):
            raise ValueError("empty or repeated policy participant")
        ordered = tuple(sorted(visits, key=lambda v: (v.subject, v.month)))
        seen = set()
        for visit in ordered:
            person = people.get(visit.subject)
            if person is None or visit.month > person.end_month:
                raise ValueError("opportunity outside surveillance course")
            marker = (visit.subject, visit.month)
            if marker in seen:
                raise ValueError("duplicate biopsy opportunity")
            seen.add(marker)
            if visit.positive_if_sampled and (
                person.onset_month is None or visit.month < person.onset_month
            ):
                raise ValueError("positive biopsy before latent onset")
        return cls(people, ordered)

    def replay(self, selected: Iterable[bool]) -> BudgetResult:
        selected = tuple(selected)
        if len(selected) != len(self.options):
            raise ValueError("one policy decision per opportunity required")
        detected: dict[int, float] = {}
        biopsies = 0
        for visit, flag in zip(self.options, selected):
            if not flag or visit.subject in detected:
                continue
            biopsies += 1
            if visit.positive_if_sampled:
                detected[visit.subject] = visit.month
        delays = []
        for key, month in detected.items():
            onset = self.timelines[key].onset_month
            if onset is None:
                raise ValueError("missing onset for positive potential outcome")
            delays.append(month - onset)
        events = sum(t.onset_month is not None for t in self.timelines.values())
        years = sum(t.end_month for t in self.timelines.values()) / 12
        return BudgetResult(
            biopsies,
            len(delays),
            events,
            biopsies - len(delays),
            years,
            len(delays) / events if events else None,
            100 * biopsies / years,
            Distribution.describe(delays),
        )

    def fixed(self) -> BudgetResult:
        return self.replay(v.protocol for v in self.options)

    def threshold(self, threshold: float) -> BudgetResult:
        if not 0 <= threshold <= 1:
            raise ValueError("invalid risk threshold")
        return self.replay(v.risk >= threshold for v in self.options)

    def frontier(self) -> list[tuple[float, BudgetResult]]:
        cuts = sorted({v.risk for v in self.options}, reverse=True)
        return [(cut, self.threshold(cut)) for cut in cuts]

    def within_budget(self, count: int) -> tuple[float | None, BudgetResult]:
        if count < 0:
            raise ValueError("negative procedure budget")
        feasible = [(t, r) for t, r in self.frontier() if r.biopsies <= count]
        if not feasible:
            return None, self.replay(False for _ in self.options)
        return max(feasible, key=lambda pair: (pair[1].biopsies, pair[0]))

    def at_detection(self, target: float) -> tuple[float, BudgetResult] | None:
        if not 0 <= target <= 1:
            raise ValueError("invalid detection target")
        feasible = [
            (t, r)
            for t, r in self.frontier()
            if r.detection is not None and r.detection >= target
        ]
        if not feasible:
            return None
        return min(feasible, key=lambda pair: (pair[1].biopsies, -pair[0]))


@dataclass(frozen=True)
class Costs:
    procedures_avoided: float
    savings: float
    extra_cost: float
    net_savings: float
    complications_avoided: float


def cost_difference(
    usual: BudgetResult,
    alternative: BudgetResult,
    procedure_cost: float,
    extra_per_1000py: float,
    complication_probability: float,
) -> Costs:
    if (
        min(procedure_cost, extra_per_1000py) < 0
        or not 0 <= complication_probability <= 1
    ):
        raise ValueError("invalid cost or complication assumption")
    difference = (usual.biopsies_per_100py - alternative.biopsies_per_100py) * 10
    savings = difference * procedure_cost
    return Costs(
        difference,
        savings,
        extra_per_1000py,
        savings - extra_per_1000py,
        difference * complication_probability,
    )


@dataclass(frozen=True)
class ReaderDecision:
    subject: int
    observed: bool
    model: bool
    clinician: bool


@dataclass(frozen=True)
class OperatingPoint:
    count: int
    positives: int
    sensitivity: float | None
    specificity: float | None


def operating_point(
    outcomes: Sequence[bool], actions: Sequence[bool]
) -> OperatingPoint:
    if len(outcomes) != len(actions) or not outcomes:
        raise ValueError("paired outcomes and actions required")
    tp = sum(y and a for y, a in zip(outcomes, actions))
    tn = sum(not y and not a for y, a in zip(outcomes, actions))
    pos = sum(outcomes)
    neg = len(outcomes) - pos
    return OperatingPoint(
        sum(actions), tp, tp / pos if pos else None, tn / neg if neg else None
    )


def reader_policies(
    decisions: Sequence[ReaderDecision],
) -> dict[str, OperatingPoint | float]:
    outcomes = [d.observed for d in decisions]
    clinician = [d.clinician for d in decisions]
    model = [d.model for d in decisions]
    combined = [d.clinician or d.model for d in decisions]
    return {
        "clinician": operating_point(outcomes, clinician),
        "model": operating_point(outcomes, model),
        "either": operating_point(outcomes, combined),
        "concordance": float(np.mean(np.equal(clinician, model))),
    }
