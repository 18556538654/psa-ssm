from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .records import Course
from .trajectory import Landmark, Matrix, landmarks


def donor_design(course: Course, companion: float) -> list[float]:
    return [
        1.0,
        float(course.person.entry_grade - 1),
        companion,
        float(course.visits[0].has_image),
    ]


@dataclass(frozen=True)
class DonorPool:
    coefficients: Matrix
    scores: Matrix
    observed: Matrix

    @classmethod
    def fit(cls, design: Matrix, target: Matrix, rng: np.random.Generator) -> DonorPool:
        indices = rng.integers(len(target), size=len(target))
        beta = np.linalg.lstsq(design[indices], target[indices], rcond=None)[0]
        return cls(np.asarray(beta, dtype=np.float64), design @ beta, target)

    def match(self, predictors: list[float], rng: np.random.Generator) -> float:
        score = np.dot(predictors, self.coefficients)
        neighbours = np.argsort(np.abs(self.scores - score), kind="stable")[:5]
        return float(self.observed[rng.choice(neighbours)])


@dataclass(frozen=True)
class EntryDraw:
    age_pool: DonorPool
    antigen_pool: DonorPool
    typical_psa: float
    seed: int

    def fill(self, course: Course) -> float:
        if course.person.age is not None:
            return course.person.age
        psa = course.visits[0].psa
        x = donor_design(course, math.log(self.typical_psa if psa is None else psa))
        return self.age_pool.match(
            x, np.random.default_rng([self.seed, course.person.key, 0])
        )

    def antigen(self, course: Course, age: float) -> float:
        value = course.visits[0].psa
        if value is not None:
            return value
        predictors = donor_design(course, (age - 65) / 10)
        return math.exp(
            self.antigen_pool.match(
                predictors, np.random.default_rng([self.seed, course.person.key, 1])
            )
        )


def imputation_draws(
    courses: Sequence[Course], count: int, seed: int
) -> list[EntryDraw]:
    if count < 1:
        raise ValueError("at least one imputation required")
    age_donors = [c for c in courses if c.person.age is not None]
    psa_donors = [c for c in courses if c.visits[0].psa is not None]
    if not age_donors or not psa_donors:
        raise ValueError("observed age and entry antigen donors required")
    ages = np.array([c.person.age for c in age_donors], dtype=float)
    psas = np.array([c.visits[0].psa for c in psa_donors], dtype=float)
    typical = float(np.median(psas))
    median_age = float(np.median(ages))
    age_design = np.array(
        [donor_design(c, math.log(c.visits[0].psa or typical)) for c in age_donors]
    )
    psa_design = np.array(
        [
            donor_design(
                c,
                ((c.person.age if c.person.age is not None else median_age) - 65) / 10,
            )
            for c in psa_donors
        ]
    )
    outputs = []
    for stream in np.random.SeedSequence(seed).spawn(count):
        rng = np.random.default_rng(stream)
        outputs.append(
            EntryDraw(
                DonorPool.fit(age_design, ages, rng),
                DonorPool.fit(psa_design, np.log(psas), rng),
                typical,
                int(rng.integers(0, 2**31)),
            )
        )
    return outputs


def build_landmarks(
    courses: Sequence[Course], draw: EntryDraw, spacing: float = 12
) -> list[Landmark]:
    result: list[Landmark] = []
    for course in courses:
        age = draw.fill(course)
        result.extend(landmarks(course, age, spacing, draw.antigen(course, age)))
    return result
