from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit, logit

from .discrimination import Recalibration
from .followup import HorizonSample, integer, probability, vector
from .trajectory import Matrix


def logistic_fit(
    design: Matrix, response: Matrix, weights: Matrix, ridge: float = 0.0
) -> Matrix:
    if (
        design.ndim != 2
        or design.shape[0] != response.size
        or weights.shape != response.shape
    ):
        raise ValueError("inconsistent logistic design")
    if not np.isfinite(design).all() or np.any(weights < 0) or ridge < 0:
        raise ValueError("invalid design or weights")
    if (
        not np.isin(response, (0, 1)).all()
        or len(np.unique(response[weights > 0])) != 2
    ):
        raise ValueError("both binary outcomes required")
    penalty = np.full(design.shape[1], ridge)
    penalty[0] = 0

    def objective(beta: Matrix) -> tuple[float, Matrix]:
        eta = design @ beta
        residual = expit(eta) - response
        likelihood = np.logaddexp(0, eta) - response * eta
        return (
            float(weights @ likelihood + 0.5 * penalty @ (beta**2)),
            design.T @ (weights * residual) + penalty * beta,
        )

    solution = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-8},
    )
    if not solution.success:
        raise ValueError("logistic fit did not converge")
    return np.asarray(solution.x, dtype=float)


def recalibrate(sample: HorizonSample, risk: ArrayLike) -> Recalibration:
    y, p, w = sample.known(risk)
    x = logit(np.clip(p, 1e-8, 1 - 1e-8))
    if np.ptp(x) < 1e-10:
        raise ValueError("calibration slope unidentified for constant risk")
    beta = logistic_fit(np.column_stack((np.ones(len(x)), x)), y, w)
    return Recalibration(float(beta[0]), float(beta[1]))


@dataclass(frozen=True)
class RiskBin:
    lower: float
    upper: float
    size: int
    known: int
    predicted: float
    observed: float


def risk_bins(sample: HorizonSample, risk: ArrayLike, count: int = 10) -> list[RiskBin]:
    p = probability(risk)
    sample.known(p)
    if count < 1:
        raise ValueError("positive number of groups required")
    limits = np.unique(np.quantile(p, np.linspace(0, 1, count + 1)))
    groups = np.searchsorted(limits[1:-1], p, side="left")
    output = []
    for k in np.unique(groups):
        selected = groups == k
        weight = sample.weight[selected]
        if weight.sum() == 0:
            continue
        scores = p[selected]
        y = sample.outcome[selected]
        output.append(
            RiskBin(
                float(scores.min()),
                float(scores.max()),
                len(scores),
                int(np.sum(weight > 0)),
                float(scores.mean()),
                float(weight @ y / weight.sum()),
            )
        )
    return output


def calibration_distance(bins: Sequence[RiskBin]) -> float:
    total = sum(b.size for b in bins)
    if not total:
        raise ValueError("no supported bins")
    return sum(b.size * abs(b.observed - b.predicted) for b in bins) / total


@dataclass(frozen=True)
class RiskInterval:
    radius: float
    level: float
    calibration_keys: frozenset[int]

    @classmethod
    def fit(
        cls,
        estimated: ArrayLike,
        reference: ArrayLike,
        keys: ArrayLike,
        fitting_keys: Sequence[int],
        level: float = 0.90,
        scale: ArrayLike | None = None,
    ) -> RiskInterval:
        p = probability(estimated)
        target = probability(reference)
        ids = integer(keys)
        if p.shape != target.shape or p.shape != ids.shape or not 0 < level < 1:
            raise ValueError("invalid calibration observations or level")
        distinct = frozenset(int(i) for i in ids)
        if distinct.intersection(fitting_keys):
            raise ValueError("fitting and calibration overlap")
        if len(distinct) != len(ids):
            raise ValueError(
                "one independent reference risk per calibration participant required"
            )
        scales = np.ones_like(p) if scale is None else vector(scale, positive=True)
        if scales.shape != p.shape:
            raise ValueError("misaligned interval scales")
        residuals = np.abs(target - p) / scales
        rank = int(np.ceil((len(p) + 1) * level))
        radius = (
            float(np.partition(residuals, rank - 1)[rank - 1])
            if rank <= len(p)
            else np.inf
        )
        return cls(radius, level, distinct)

    def bounds(
        self, risks: ArrayLike, scale: ArrayLike | None = None
    ) -> tuple[Matrix, Matrix]:
        p = probability(risks)
        width = np.ones_like(p) if scale is None else vector(scale, positive=True)
        if width.shape != p.shape:
            raise ValueError("misaligned query scales")
        return np.maximum(0, p - self.radius * width), np.minimum(
            1, p + self.radius * width
        )

    def assess(
        self,
        estimates: ArrayLike,
        reference: ArrayLike,
        keys: ArrayLike,
        scale: ArrayLike | None = None,
    ) -> tuple[float, float]:
        ids = integer(keys)
        if self.calibration_keys.intersection(int(i) for i in ids):
            raise ValueError("assessment overlaps calibration")
        lo, hi = self.bounds(estimates, scale)
        truth = probability(reference)
        if truth.shape != lo.shape or ids.shape != lo.shape:
            raise ValueError("misaligned interval assessment")
        return float(np.mean((lo <= truth) & (truth <= hi))), float(np.median(hi - lo))
