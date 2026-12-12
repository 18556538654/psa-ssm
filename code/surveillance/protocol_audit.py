from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .descriptive import Distribution


@dataclass(frozen=True)
class LoggedVisit:
    subject: int
    encounter: int
    day: float
    last_psa_day: float | None
    prior_image: bool
    risk: float | None
    already_ordered: bool
    latency_ms: float | None
    reviewed_day: float | None
    action_day: float | None
    displayed: bool

    def __post_init__(self) -> None:
        if self.subject < 0 or self.encounter < 0 or not np.isfinite(self.day):
            raise ValueError("invalid research encounter")
        if self.risk is not None and not 0 <= self.risk <= 1:
            raise ValueError("invalid historical risk")
        if self.last_psa_day is not None and self.last_psa_day > self.day:
            raise ValueError("future PSA entered as a historical result")
        if self.latency_ms is not None and (
            not np.isfinite(self.latency_ms) or self.latency_ms < 0
        ):
            raise ValueError("invalid latency")
        for t in (self.reviewed_day, self.action_day):
            if t is not None and t < self.day:
                raise ValueError("response precedes encounter")


@dataclass(frozen=True)
class WindowCounts:
    eligible: int
    scored: int
    excluded: dict[str, int]
    coverage: float
    alerts: int
    coincident: int
    new: int
    alerted_change_60d: int
    reviewed_within_72h: int
    latency: Distribution


def window_counts(
    visits: Sequence[LoggedVisit], open_label: bool, threshold: float = 0.20
) -> WindowCounts:
    if not visits or not 0 < threshold < 1:
        raise ValueError("nonempty window and interior threshold required")
    seen: set[tuple[int, int]] = set()
    excluded = {
        "duplicate": 0,
        "no_recent_psa": 0,
        "no_prior_image": 0,
        "missing_score": 0,
    }
    scored: list[LoggedVisit] = []
    for visit in visits:
        if visit.displayed and not open_label:
            raise ValueError("score displayed during a silent window")
        key = (visit.subject, visit.encounter)
        if key in seen:
            excluded["duplicate"] += 1
            continue
        seen.add(key)
        if visit.last_psa_day is None or visit.day - visit.last_psa_day > 120:
            excluded["no_recent_psa"] += 1
        elif not visit.prior_image:
            excluded["no_prior_image"] += 1
        elif visit.risk is None:
            excluded["missing_score"] += 1
        else:
            scored.append(visit)
    alerts = [v for v in scored if v.risk is not None and v.risk >= threshold]
    coincident = sum(v.already_ordered for v in alerts)
    changes = sum(
        v.displayed and v.action_day is not None and v.action_day - v.day <= 60
        for v in alerts
    )
    reviewed = sum(
        v.displayed and v.reviewed_day is not None and v.reviewed_day - v.day <= 3
        for v in alerts
    )
    latency = [v.latency_ms for v in scored if v.latency_ms is not None]
    return WindowCounts(
        len(visits),
        len(scored),
        excluded,
        len(scored) / len(visits),
        len(alerts),
        coincident,
        len(alerts) - coincident,
        changes,
        reviewed,
        Distribution.describe(latency),
    )


@dataclass(frozen=True)
class Confirmed:
    subject: int
    day: float
    grade: int
    additional_delay_months: float | None


@dataclass(frozen=True)
class MissRegister:
    confirmed: int
    preceding_high: int
    preceding_low: int
    no_prior_score: int
    aggressive_misses: int
    aggressive_delay: Distribution


def misses(
    events: Sequence[Confirmed], visits: Sequence[LoggedVisit], threshold: float = 0.20
) -> MissRegister:
    if len({e.subject for e in events}) != len(events):
        raise ValueError(
            "only the first reclassification per subject belongs in the register"
        )
    history: dict[int, list[LoggedVisit]] = {}
    for v in visits:
        if v.risk is not None:
            history.setdefault(v.subject, []).append(v)
    missing = high = low = aggressive = 0
    delays = []
    for event in events:
        previous = [v for v in history.get(event.subject, []) if v.day < event.day]
        if not previous:
            missing += 1
            continue
        last = max(previous, key=lambda v: v.day)
        if last.risk is not None and last.risk >= threshold:
            high += 1
        else:
            low += 1
            if event.grade >= 3:
                aggressive += 1
                if event.additional_delay_months is not None:
                    delays.append(event.additional_delay_months)
    return MissRegister(
        len(events), high, low, missing, aggressive, Distribution.describe(delays)
    )


@dataclass(frozen=True)
class DriftReview:
    distance_exceeded: bool
    sufficient_events: bool
    low_discrimination: bool


def review_drift(
    distance: float, auc_30d: float | None, events_30d: int
) -> DriftReview:
    if not 0 <= distance <= 1 or events_30d < 0:
        raise ValueError("invalid retrospective monitoring observation")
    if auc_30d is not None and not 0 <= auc_30d <= 1:
        raise ValueError("invalid rolling AUC")
    sufficient = events_30d >= 40
    return DriftReview(
        distance >= 0.030,
        sufficient,
        sufficient and auc_30d is not None and auc_30d < 0.78,
    )
