from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .records import Course, End
from .trajectory import Matrix


@dataclass(frozen=True)
class LogSeries:
    years: Matrix
    log_psa: Matrix
    end_year: float
    event: bool

    @classmethod
    def from_course(cls, course: Course, until: float | None = None) -> LogSeries:
        limit = course.person.end_month if until is None else until
        if not 0 <= limit <= course.person.end_month:
            raise ValueError("PSA window outside follow-up")
        values = [
            (v.month / 12, np.log(v.psa))
            for v in course.visits
            if v.psa is not None and v.month <= limit
        ]
        years = np.array([x[0] for x in values], dtype=float)
        log_psa = np.array([x[1] for x in values], dtype=float)
        return cls(
            years,
            log_psa,
            limit / 12,
            until is None and course.person.end == End.UPGRADE,
        )


@dataclass(frozen=True)
class JointParameters:
    intercept: float
    slope: float
    sd_intercept: float
    sd_slope: float
    noise: float
    scale: float
    shape: float
    association: float

    @classmethod
    def decode(cls, x: Matrix) -> JointParameters:
        a, b, noise, scale, shape = np.exp(x[2:7])
        return cls(float(x[0]), float(x[1]), a, b, noise, scale, shape, float(x[7]))


@dataclass(frozen=True)
class Quadrature:
    intercept: Matrix
    slope: Matrix
    weights: Matrix

    @classmethod
    def hermite(cls, order: int) -> Quadrature:
        if order < 2:
            raise ValueError("mixed effects require at least two nodes")
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        x, y = np.meshgrid(np.sqrt(2) * nodes, np.sqrt(2) * nodes, indexing="ij")
        return cls(
            x.flatten(),
            y.flatten(),
            np.log(np.outer(weights, weights).flatten() / np.pi),
        )


class SharedSlope:
    def __init__(self, quadrature: Quadrature, parameters: JointParameters) -> None:
        self.nodes = quadrature
        self.params = parameters

    def cumulative_hazard(self, years: float) -> Matrix:
        p = self.params
        relative = np.exp(
            np.clip(p.association * self.nodes.slope * p.sd_slope, -55, 55)
        )
        return np.asarray((years / p.scale) ** p.shape * relative, dtype=float)

    def longitudinal_log_density(self, row: LogSeries) -> Matrix:
        p = self.params
        intercepts = p.intercept + p.sd_intercept * self.nodes.intercept
        slopes = p.slope + p.sd_slope * self.nodes.slope
        residual = row.log_psa[:, None] - intercepts - row.years[:, None] * slopes
        density = -0.5 * np.sum((residual / p.noise) ** 2, axis=0) - len(
            row.years
        ) * np.log(p.noise * np.sqrt(2 * np.pi))

        return np.asarray(density, dtype=float)

    def log_joint(self, row: LogSeries) -> Matrix:
        hazard = self.cumulative_hazard(row.end_year)
        value = self.nodes.weights + self.longitudinal_log_density(row) - hazard
        if row.event:
            value = value + np.log(hazard * self.params.shape / row.end_year)
        return value

    @classmethod
    def fit(
        cls, courses: Sequence[Course], order: int = 5, iterations: int = 240
    ) -> SharedSlope:
        table = [LogSeries.from_course(c) for c in courses]
        if not any(s.event for s in table):
            raise ValueError("at least one upgrade is required")
        nodes = Quadrature.hermite(order)
        measured = np.concatenate([s.log_psa for s in table])
        if not measured.size:
            raise ValueError("no observed PSA series")
        start = np.array(
            [
                np.median(measured),
                0.05,
                np.log(0.4),
                np.log(0.08),
                np.log(0.15),
                np.log(8),
                0,
                0,
            ]
        )

        def objective(x: Matrix) -> float:
            model = cls(nodes, JointParameters.decode(x))
            return float(-sum(logsumexp(model.log_joint(row)) for row in table))

        bounds = [
            (-4, 6),
            (-1, 2),
            (-5, 1),
            (-6, 0),
            (-5, 1),
            (-1, 6),
            (-2, 2),
            (-15, 15),
        ]
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": iterations},
        )
        if not result.success:
            raise ValueError("joint longitudinal survival fit did not converge")
        return cls(nodes, JointParameters.decode(np.asarray(result.x)))

    def risk(self, course: Course, month: float, horizon: float) -> float:
        if horizon <= 0 or month >= course.person.end_month:
            raise ValueError("invalid conditional prediction interval")
        row = LogSeries.from_course(course, month)
        current = self.log_joint(row)
        posterior = np.exp(current - logsumexp(current))
        conditional_hazard = self.cumulative_hazard(
            (month + horizon) / 12
        ) - self.cumulative_hazard(month / 12)
        return float(posterior @ -np.expm1(-conditional_hazard))
