from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit
from scipy.stats import norm

from .followup import HorizonSample, probability, vector
from .trajectory import Matrix


@dataclass(frozen=True)
class RankedCurve:
    thresholds: Matrix
    true: Matrix
    false: Matrix

    @classmethod
    def fit(cls, outcomes: Matrix, risk: Matrix, weight: Matrix) -> RankedCurve:
        order = np.argsort(-risk, kind="stable")
        sorted_risk = risk[order]
        boundaries = np.r_[sorted_risk[:-1] != sorted_risk[1:], True]
        positives = np.cumsum((weight * outcomes)[order])[boundaries]
        negatives = np.cumsum((weight * (1 - outcomes))[order])[boundaries]
        if positives[-1] <= 0 or negatives[-1] <= 0:
            raise ValueError("discrimination requires events and controls")
        return cls(
            np.r_[np.inf, sorted_risk[boundaries]],
            np.r_[0, positives],
            np.r_[0, negatives],
        )

    @property
    def auc(self) -> float:
        return float(
            np.trapezoid(self.true / self.true[-1], self.false / self.false[-1])
        )

    @property
    def average_precision(self) -> float:
        precision = self.true[1:] / (self.true[1:] + self.false[1:])
        return float(np.dot(np.diff(self.true) / self.true[-1], precision))

    def at_specificity(self, specificity: float) -> float:
        if not 0 <= specificity <= 1:
            raise ValueError("specificity outside unit interval")
        feasible = self.false <= (1 - specificity + 1e-14) * self.false[-1]
        return float(self.true[feasible][-1] / self.true[-1])


def curve(sample: HorizonSample, risk: ArrayLike) -> RankedCurve:
    return RankedCurve.fit(*sample.known(risk))


def brier(sample: HorizonSample, risk: ArrayLike) -> float:
    y, p, w = sample.known(risk)
    return float(w @ ((y - p) ** 2) / sample.population)


def net_benefit(sample: HorizonSample, risk: ArrayLike, threshold: float) -> float:
    if not 0 < threshold < 1:
        raise ValueError("decision threshold must be interior")
    y, p, w = sample.known(risk)
    selected = p >= threshold
    utility = y - (1 - y) * threshold / (1 - threshold)
    return float(w[selected] @ utility[selected] / sample.population)


def continuous_nri(sample: HorizonSample, new: ArrayLike, prior: ArrayLike) -> float:
    y, score, weight = sample.known(new)
    _, base, _ = sample.known(prior)
    direction = np.sign(score - base)
    yes = weight * y
    no = weight * (1 - y)
    if yes.sum() == 0 or no.sum() == 0:
        raise ValueError("reclassification needs both outcomes")
    return float(direction @ yes / yes.sum() - direction @ no / no.sum())


def expected_observed(sample: HorizonSample, risk: ArrayLike) -> float:
    p = probability(risk)
    sample.known(p)
    observed = sample.weight @ sample.outcome
    if observed == 0:
        raise ValueError("no observed events for ratio")
    return float(p.sum() / observed)


def mid_placement(scores: Matrix, comparison: Matrix) -> Matrix:
    ordered = np.sort(comparison)
    left = np.searchsorted(ordered, scores, side="left")
    right = np.searchsorted(ordered, scores, side="right")
    return (left + right) / (2 * len(ordered))


@dataclass(frozen=True)
class PairedAUC:
    difference: float
    standard_error: float
    p_value: float


def delong(outcomes: ArrayLike, first: ArrayLike, second: ArrayLike) -> PairedAUC:
    y = vector(outcomes)
    a, b = probability(first), probability(second)
    if a.shape != y.shape or b.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("paired binary outcomes required")
    yes = y == 1
    no = ~yes
    if min(yes.sum(), no.sum()) < 2:
        raise ValueError("two observations per class required")
    dcase = mid_placement(a[yes], a[no]) - mid_placement(b[yes], b[no])
    dcontrol = mid_placement(b[no], b[yes]) - mid_placement(a[no], a[yes])
    variance = np.var(dcase, ddof=1) / yes.sum() + np.var(dcontrol, ddof=1) / no.sum()
    difference = float(dcase.mean())
    se = math.sqrt(variance)
    p = float(2 * norm.sf(abs(difference) / se)) if se else float(difference == 0)
    return PairedAUC(difference, se, p)


@dataclass(frozen=True)
class Bootstrap:
    point: float
    low: float
    high: float
    valid: int
    attempted: int
    standard_error: float


def cluster_interval(
    subjects: NDArray[np.int64],
    statistic: Callable[[NDArray[np.int64]], float],
    seed: int,
    draws: int = 1000,
    confidence: float = 0.95,
) -> Bootstrap:
    if draws < 2 or not 0 < confidence < 1:
        raise ValueError("invalid interval settings")
    unique = np.unique(subjects)
    if len(unique) < 2:
        raise ValueError("resampling requires two participants")
    groups = [np.flatnonzero(subjects == u) for u in unique]
    point = statistic(np.arange(len(subjects)))
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(draws):
        sample = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[j] for j in sample])
        value = statistic(indices)
        if np.isfinite(value):
            replicates.append(value)
    if len(replicates) < 2:
        raise ValueError("too few estimable bootstrap replicates")
    alpha = (1 - confidence) / 2
    low, high = np.quantile(replicates, (alpha, 1 - alpha))
    return Bootstrap(
        float(point),
        float(low),
        float(high),
        len(replicates),
        draws,
        float(np.std(replicates, ddof=1)),
    )


@dataclass(frozen=True)
class Recalibration:
    intercept: float
    slope: float

    def apply(self, probability_values: ArrayLike) -> Matrix:
        p = probability(probability_values)
        x = logit(np.clip(p, 1e-8, 1 - 1e-8))
        return np.asarray(expit(self.intercept + self.slope * x), dtype=float)
