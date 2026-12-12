from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .trajectory import Landmark, Matrix


@dataclass(frozen=True)
class RiskPanel:
    identifiers: tuple[tuple[int, float], ...]
    endpoints: tuple[tuple[float, int], ...]
    horizons: tuple[float, ...]

    @classmethod
    def index(cls, rows: Sequence[Landmark], horizons: Sequence[float]) -> RiskPanel:
        identifiers = tuple((row.key, row.month) for row in rows)
        endpoints = tuple((row.remaining, row.cause) for row in rows)
        if len(set(identifiers)) != len(rows) or not rows:
            raise ValueError("pooled estimates require distinct observed landmarks")
        if not horizons or len(set(horizons)) != len(horizons) or min(horizons) <= 0:
            raise ValueError("invalid pooled risk horizons")
        return cls(identifiers, endpoints, tuple(horizons))


class RiskPool:
    def __init__(self, index: RiskPanel) -> None:
        self.index = index
        shape = (len(index.identifiers), len(index.horizons))
        self.mean = np.zeros(shape)
        self.sum_squared_deviation = np.zeros_like(self.mean)
        self.draws: set[int] = set()

    def append(self, draw: int, index: RiskPanel, estimates: Matrix) -> None:
        if draw in self.draws or draw < 0:
            raise ValueError("repeated or negative imputation index")
        if index != self.index or self.mean.shape != estimates.shape:
            raise ValueError(
                "landmarks, endpoints or horizons changed between imputations"
            )
        if not np.all((estimates >= 0) & (estimates <= 1)):
            raise ValueError("invalid completed-data risk estimates")
        self.draws.add(draw)
        delta = estimates - self.mean
        self.mean += delta / len(self.draws)
        self.sum_squared_deviation += delta * (estimates - self.mean)

    def combined(self, expected: int) -> Matrix:
        if expected < 1 or self.draws != set(range(expected)):
            raise ValueError("imputation sequence incomplete")
        return self.mean.copy()

    def variation(self) -> dict[str, object]:
        if len(self.draws) < 2:
            return {"draws": len(self.draws), "between_fit_sd": None}
        variance = self.sum_squared_deviation / (len(self.draws) - 1)
        deviation = np.sqrt(np.maximum(variance, 0))
        summaries = {}
        for j, h in enumerate(self.index.horizons):
            distribution = deviation[:, j]
            summaries[f"month_{h:g}"] = {
                "median": float(np.median(distribution)),
                "p90": float(np.quantile(distribution, 0.90)),
                "maximum": float(distribution.max()),
            }
        return {"draws": len(self.draws), "between_fit_sd": summaries}
