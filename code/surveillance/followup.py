from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .records import End
from .trajectory import Landmark, Matrix


def vector(input_values: ArrayLike, *, positive: bool = False) -> Matrix:
    values = np.asarray(input_values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("expected nonempty finite vector")
    if positive and np.any(values <= 0):
        raise ValueError("expected strictly positive values")
    return values


def probability(values: ArrayLike) -> Matrix:
    result = vector(values)
    if np.any((result < 0) | (result > 1)):
        raise ValueError("probability outside unit interval")
    return result


def integer(values: ArrayLike) -> NDArray[np.int64]:
    result = vector(values)
    if np.any(result != np.floor(result)):
        raise ValueError("non-integral identifier or endpoint")
    return result.astype(np.int64)


@dataclass(frozen=True)
class Followup:
    subject: NDArray[np.int64]
    time: Matrix
    cause: NDArray[np.int64]

    def __post_init__(self) -> None:
        if (
            self.time.ndim != 1
            or not self.time.size
            or self.time.shape != self.cause.shape
            or self.time.shape != self.subject.shape
        ):
            raise ValueError("misaligned follow-up records")
        if not np.isfinite(self.time).all() or np.any(self.time <= 0):
            raise ValueError("invalid follow-up duration")
        if not np.isin(self.cause, list(End)).all():
            raise ValueError("invalid cause")

    @classmethod
    def arrays(cls, subject: ArrayLike, time: ArrayLike, cause: ArrayLike) -> Followup:
        return cls(integer(subject), vector(time, positive=True), integer(cause))

    @classmethod
    def from_landmarks(cls, rows: Sequence[Landmark]) -> Followup:
        return cls.arrays(
            [r.key for r in rows], [r.remaining for r in rows], [r.cause for r in rows]
        )

    def take(self, index: NDArray[np.int64] | NDArray[np.bool_]) -> Followup:
        return Followup(self.subject[index], self.time[index], self.cause[index])


@dataclass(frozen=True)
class LifeTable:
    times: Matrix
    at_risk: NDArray[np.int64]
    censored: NDArray[np.int64]
    upgrade: NDArray[np.int64]
    treatment: NDArray[np.int64]

    @classmethod
    def fit(cls, rows: Followup) -> LifeTable:
        times, bins = np.unique(rows.time, return_inverse=True)
        n = len(times)
        counts = np.bincount(bins, minlength=n)
        risk = len(rows.time) - np.r_[0, counts.cumsum()[:-1]]
        events = [np.bincount(bins[rows.cause == cause], minlength=n) for cause in End]
        return cls(times, risk, events[0], events[1], events[2])

    def incidence(self) -> tuple[Matrix, Matrix, Matrix]:
        event = self.upgrade + self.treatment
        surv = np.cumprod(1 - event / self.at_risk)
        prior = np.r_[1, surv[:-1]]
        upgrade = np.cumsum(prior * self.upgrade / self.at_risk)
        treatment = np.cumsum(prior * self.treatment / self.at_risk)
        return (
            surv.astype(np.float64),
            upgrade.astype(np.float64),
            treatment.astype(np.float64),
        )


@dataclass(frozen=True)
class Censoring:
    time: Matrix
    after: Matrix

    @classmethod
    def fit(cls, rows: Followup) -> Censoring:
        life = LifeTable.fit(rows)
        risk = life.at_risk - life.upgrade - life.treatment
        hazard = np.divide(
            life.censored, risk, out=np.zeros_like(life.times), where=risk > 0
        )
        return cls(life.times, np.cumprod(1 - hazard))

    def survival(self, times: ArrayLike, before: bool = False) -> Matrix:
        q = np.asarray(times, dtype=float)
        if not np.all(np.isfinite(q)) or np.any(q < 0):
            raise ValueError("invalid censoring query time")
        index = np.searchsorted(self.time, q, side="left" if before else "right")
        return np.asarray(np.r_[1.0, self.after][index])

    def inverse(self, times: ArrayLike, before: bool = False) -> Matrix:
        survival = self.survival(times, before)
        if np.any(survival <= 0):
            raise ValueError("censoring survival has exhausted support")
        return 1 / survival


@dataclass(frozen=True)
class HorizonSample:
    outcome: Matrix
    weight: Matrix
    population: int

    @classmethod
    def at(cls, rows: Followup, horizon: float, censoring: Censoring) -> HorizonSample:
        if horizon <= 0 or not np.isfinite(horizon):
            raise ValueError("invalid landmark horizon")
        occurred = rows.time <= horizon
        known_event = occurred & (rows.cause != End.CENSORED)
        free = (rows.time > horizon) | (
            (rows.time == horizon) & (rows.cause == End.CENSORED)
        )
        weight = np.zeros_like(rows.time)
        if known_event.any():
            weight[known_event] = censoring.inverse(rows.time[known_event], before=True)
        if free.any():
            weight[free] = censoring.inverse([horizon], before=True)[0]
        outcome = (occurred & (rows.cause == End.UPGRADE)).astype(float)
        return cls(outcome, weight, len(rows.time))

    def known(self, risk: ArrayLike) -> tuple[Matrix, Matrix, Matrix]:
        p = probability(risk)
        if p.shape != self.weight.shape:
            raise ValueError("scores and follow-up disagree")
        selected = self.weight > 0
        if not np.any(selected):
            raise ValueError("no known outcome")
        return self.outcome[selected], p[selected], self.weight[selected]
