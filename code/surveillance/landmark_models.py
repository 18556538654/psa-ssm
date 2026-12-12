from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .calibration import logistic_fit
from .followup import HorizonSample
from .records import Course, End
from .trajectory import Landmark, Matrix, Standardization, encode


def trigger(row: Landmark) -> bool:
    values = row.history.values[row.length - 1]
    density, score, doubling = values[[1, 5, 9]]
    return bool(density > 0.15 or score >= 4 or doubling < 3)


@dataclass(frozen=True)
class Spline:
    knots: Matrix

    @classmethod
    def fit(cls, values: Matrix) -> Spline:
        return cls(np.unique(np.quantile(values, [0.05, 0.35, 0.65, 0.95])))

    def basis(self, x: Matrix) -> Matrix:
        columns = [x]
        if self.knots.size < 3:
            return x[:, None]
        last, previous = self.knots[-1], self.knots[-2]
        span = last - self.knots[0]
        right = np.maximum(x - last, 0) ** 3
        middle = np.maximum(x - previous, 0) ** 3
        for k in self.knots[:-2]:
            left = np.maximum(x - k, 0) ** 3
            corrected = (
                left
                - (last - k) / (last - previous) * middle
                + (previous - k) / (last - previous) * right
            )
            columns.append(corrected / span**2)
        return np.column_stack(columns)


def last_matrix(rows: Sequence[Landmark], scales: Standardization) -> Matrix:
    last = np.stack([row.history.values[row.length - 1] for row in rows])
    static = np.asarray([row.static for row in rows])
    return np.column_stack((static, scales.transform(last)))


@dataclass(frozen=True)
class LandmarkLogistic:
    scales: Standardization
    splines: tuple[Spline, ...]
    beta: Matrix

    @staticmethod
    def design(x: Matrix, splines: Sequence[Spline]) -> Matrix:
        return np.column_stack(
            [np.ones(len(x)), *(s.basis(x[:, j]) for j, s in enumerate(splines))]
        )

    @classmethod
    def fit(
        cls,
        rows: Sequence[Landmark],
        scales: Standardization,
        sample: HorizonSample,
        ridge: float = 0.01,
    ) -> LandmarkLogistic:
        x = last_matrix(rows, scales)
        splines = tuple(Spline.fit(feature) for feature in x.T)
        design = cls.design(x, splines)
        beta = logistic_fit(design, sample.outcome, sample.weight, ridge)
        return cls(scales, splines, beta)

    def risk(self, rows: Sequence[Landmark]) -> Matrix:
        design = self.design(last_matrix(rows, self.scales), self.splines)
        return np.asarray(expit(design @ self.beta))


@dataclass(frozen=True)
class CountingProcess:
    start: Matrix
    stop: Matrix
    covariates: Matrix
    status: Matrix

    def __post_init__(self) -> None:
        if (
            self.start.ndim != 1
            or self.stop.shape != self.start.shape
            or self.status.shape != self.start.shape
        ):
            raise ValueError("misaligned counting process")
        if self.covariates.ndim != 2 or len(self.covariates) != len(self.stop):
            raise ValueError("invalid time-dependent covariates")
        if np.any(self.start >= self.stop) or np.any(self.start < 0):
            raise ValueError("risk intervals must have positive length")
        if not np.isfinite(self.covariates).all() or not np.isfinite(self.stop).all():
            raise ValueError("invalid counting-process data")
        if not np.isin(self.status, list(End)).all():
            raise ValueError("invalid event code")

    @classmethod
    def from_courses(
        cls, courses: Sequence[Course], scales: Standardization
    ) -> CountingProcess:
        starts: list[float] = []
        stops: list[float] = []
        values: list[Matrix] = []
        outcomes: list[int] = []
        for course in courses:
            features = encode(course)
            normalized = scales.transform(features.values)
            for i, lo in enumerate(features.months):
                terminal = i + 1 == len(features.months)
                hi = course.person.end_month if terminal else features.months[i + 1]
                starts.append(float(lo))
                stops.append(float(hi))
                values.append(normalized[i, [0, 8]])
                outcomes.append(int(course.person.end) if terminal else 0)
        return cls(
            np.asarray(starts), np.asarray(stops), np.stack(values), np.array(outcomes)
        )


@dataclass(frozen=True)
class CoxFit:
    beta: Matrix
    times: Matrix
    increments: Matrix

    @classmethod
    def fit(cls, data: CountingProcess, event: End, ridge: float = 0.01) -> CoxFit:
        selected = data.status == event
        times = np.unique(data.stop[selected])
        if not times.size or event == End.CENSORED:
            raise ValueError("cause-specific Cox requires failures")
        risk = [(data.start < t) & (data.stop >= t) for t in times]
        failures = [selected & (data.stop == t) for t in times]
        deaths = np.array([np.sum(f) for f in failures])
        observed = data.covariates[selected].sum(axis=0)

        def objective(beta: Matrix) -> tuple[float, Matrix]:
            lp = data.covariates @ beta
            loss = -observed @ beta + 0.5 * ridge * (beta @ beta)
            gradient = -observed + ridge * beta
            for at_risk, d in zip(risk, deaths):
                log_total = logsumexp(lp[at_risk])
                loss += d * log_total
                mean = np.exp(lp[at_risk] - log_total) @ data.covariates[at_risk]
                gradient = gradient + d * mean
            return float(loss), gradient

        result = minimize(
            objective, np.zeros(data.covariates.shape[1]), method="L-BFGS-B", jac=True
        )
        if not result.success:
            raise ValueError("Cox fit did not converge")
        beta = np.asarray(result.x)
        lp = data.covariates @ beta
        increments = np.array(
            [d * np.exp(-logsumexp(lp[at_risk])) for d, at_risk in zip(deaths, risk)]
        )
        return cls(beta, times, increments)

    def jump(self, times: Matrix, covariate: Matrix) -> Matrix:
        indices = np.searchsorted(self.times, times)
        safe = np.minimum(indices, len(self.times) - 1)
        return np.where(
            times == self.times[safe],
            self.increments[safe] * np.exp(covariate @ self.beta),
            0,
        )


@dataclass(frozen=True)
class TimeDependentCox:
    upgrade: CoxFit
    treatment: CoxFit
    scales: Standardization

    @classmethod
    def fit(
        cls, courses: Sequence[Course], scales: Standardization
    ) -> TimeDependentCox:
        data = CountingProcess.from_courses(courses, scales)
        return cls(
            CoxFit.fit(data, End.UPGRADE), CoxFit.fit(data, End.TREATMENT), scales
        )

    def risk(self, row: Landmark, horizon: float) -> float:
        times = np.union1d(self.upgrade.times, self.treatment.times)
        times = times[(times > row.month) & (times <= row.month + horizon)]
        x = self.scales.transform(row.history.values[row.length - 1])[[0, 8]]
        up = self.upgrade.jump(times, x)
        tx = self.treatment.jump(times, x)
        total = up + tx
        if not total.size:
            return 0.0
        before = np.exp(-np.r_[0, total.cumsum()[:-1]])
        return float(np.sum(before * -np.expm1(-total) * up / total))
