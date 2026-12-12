from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .records import Course, Order, Visit

Matrix = NDArray[np.float64]
VALUES = (
    "psa",
    "density",
    "volume",
    "cores",
    "involvement",
    "image_score",
    "lesions_ge3",
    "diameter_mm",
    "log_psa_velocity",
    "doubling_years",
)
MODALITIES = ("psa", "image", "biopsy")
IMAGE = (5, 6, 7)
KINETICS = (8, 9)


def kinetics(
    samples: Sequence[tuple[float, float]], month: float
) -> tuple[float | None, float | None]:
    selected = [(t, math.log(v)) for t, v in samples if month - 18 <= t <= month]
    if len(selected) < 3:
        return None, None
    slopes = [
        12 * (log_b - log_a) / (b - a)
        for i, (a, log_a) in enumerate(selected)
        for b, log_b in selected[i + 1 :]
        if b > a
    ]
    if not slopes:
        return None, None
    slope = float(np.median(slopes))
    doubling = min(10, max(0.5, math.log(2) / slope)) if slope > 0 else 10.0
    return slope, doubling


@dataclass(frozen=True)
class Encounters:
    values: Matrix
    available: Matrix
    actions: Matrix
    intervals: Matrix
    months: Matrix


class History:
    def __init__(self) -> None:
        self.tests: deque[tuple[float, float]] = deque()
        self.last: dict[str, float] = {}
        self.values = np.full(len(VALUES), np.nan)
        self.previous_month = 0.0

    def consume(self, visit: Visit) -> tuple[Matrix, Matrix, Matrix, Matrix]:
        month = visit.month
        fresh = np.zeros(len(VALUES))
        previous = [
            month - self.last[name] if name in self.last else -1.0
            for name in MODALITIES
        ]
        gaps = np.array([month - self.previous_month, *previous])
        current = (
            visit.psa,
            visit.volume,
            visit.cores,
            visit.involvement,
            visit.image_score,
            visit.lesions_ge3,
            visit.diameter_mm,
        )
        for index, value in zip((0, 2, 3, 4, 5, 6, 7), current):
            if value is not None:
                self.values[index] = value
                fresh[index] = 1
        if np.isfinite(self.values[[0, 2]]).all():
            self.values[1] = self.values[0] / self.values[2]
            fresh[1] = max(fresh[0], fresh[2])
        while self.tests and self.tests[0][0] < month - 18:
            self.tests.popleft()
        if visit.psa is not None:
            self.tests.append((month, visit.psa))
        velocity, doubling = kinetics(tuple(self.tests), month)
        self.values[8:] = (np.nan, np.nan) if velocity is None else (velocity, doubling)
        if velocity is not None and visit.psa is not None:
            fresh[8:] = 1
        for modality, present in zip(
            MODALITIES, (visit.psa is not None, visit.has_image, visit.has_biopsy)
        ):
            if present:
                self.last[modality] = month
        self.previous_month = month
        actions = np.array([float(order in visit.orders) for order in Order])
        return self.values.copy(), fresh, actions, gaps


def encode(course: Course) -> Encounters:
    history = History()
    rows = [
        history.consume(v) for v in course.visits if v.month < course.person.end_month
    ]
    v, m, a, g = (np.stack(x) for x in zip(*rows))
    months = np.array([visit.month for visit in course.visits[: len(rows)]])
    return Encounters(v, m, a, g, months)


@dataclass(frozen=True)
class Standardization:
    center: Matrix
    scale: Matrix

    @classmethod
    def fit(cls, courses: Sequence[Course]) -> Standardization:
        if not courses:
            raise ValueError("training subjects required to estimate scales")
        enc = [encode(c) for c in courses]
        values = np.concatenate([e.values for e in enc])
        available = np.concatenate([e.available for e in enc]).astype(bool)
        center = np.zeros(len(VALUES))
        scale = np.ones(len(VALUES))
        for j in range(len(VALUES)):
            observed = values[available[:, j], j]
            if observed.size:
                center[j] = np.mean(observed)
                sd = float(np.std(observed))
                if sd > 1e-8:
                    scale[j] = sd
        return cls(center, scale)

    def transform(self, values: Matrix) -> Matrix:
        return np.where(np.isfinite(values), (values - self.center) / self.scale, 0.0)


@dataclass(frozen=True)
class Landmark:
    key: int
    month: float
    remaining: float
    cause: int
    history: Encounters
    length: int
    static: tuple[float, float, float]
    last_at_risk: float


def landmarks(
    course: Course, age: float, spacing: float = 12, entry_psa: float | None = None
) -> Iterator[Landmark]:
    if spacing <= 0 or not math.isfinite(spacing) or not math.isfinite(age):
        raise ValueError("invalid age or landmark spacing")
    baseline = course.visits[0].psa if entry_psa is None else entry_psa
    if baseline is None or baseline <= 0 or not math.isfinite(baseline):
        raise ValueError("observed or imputed baseline antigen required")
    enc = encode(course)
    p = course.person
    for month in np.arange(0, p.end_month, spacing):
        length = int(np.searchsorted(enc.months, month, side="right"))
        yield Landmark(
            p.key,
            float(month),
            p.end_month - month,
            int(p.end),
            enc,
            length,
            ((age - 65) / 10, float(p.entry_grade - 1), math.log(baseline)),
            max(0.0, float(enc.months[-1]) - month),
        )


@dataclass(frozen=True)
class Batch:
    values: Tensor
    measured: Tensor
    actions: Tensor
    gaps: Tensor
    valid: Tensor
    since_visit: Tensor
    static: Tensor
    remaining: Tensor
    lower: Tensor
    cause: Tensor

    def to(self, device: str) -> Batch:
        return Batch(*(v.to(device) for v in vars(self).values()))


def pack(rows: Sequence[Landmark], scales: Standardization) -> Batch:
    if not rows:
        raise ValueError("empty landmark batch")
    width = max(r.length for r in rows)
    values = torch.zeros(len(rows), width, len(VALUES))
    measured = torch.zeros_like(values)
    actions = torch.zeros(len(rows), width, len(Order))
    gaps = torch.zeros(len(rows), width, len(MODALITIES) + 1)
    valid = torch.zeros(len(rows), width, dtype=torch.bool)
    since = torch.empty(len(rows))
    for i, row in enumerate(rows):
        stop = row.length
        history = row.history
        values[i, :stop] = torch.from_numpy(scales.transform(history.values[:stop]))
        measured[i, :stop] = torch.from_numpy(history.available[:stop])
        actions[i, :stop] = torch.from_numpy(history.actions[:stop])
        gaps[i, :stop] = torch.from_numpy(history.intervals[:stop])
        valid[i, :stop] = True
        since[i] = row.month - float(history.months[stop - 1])
    return Batch(
        values,
        measured,
        actions,
        gaps,
        valid,
        since,
        torch.tensor([r.static for r in rows], dtype=torch.float32),
        torch.tensor([r.remaining for r in rows], dtype=torch.float32),
        torch.tensor([r.last_at_risk for r in rows], dtype=torch.float32),
        torch.tensor([r.cause for r in rows], dtype=torch.long),
    )
