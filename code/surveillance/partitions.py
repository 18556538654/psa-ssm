from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from .records import Course


@dataclass(frozen=True)
class Partition:
    development: tuple[Course, ...]
    internal: tuple[Course, ...]
    temporal: tuple[Course, ...]

    def __post_init__(self) -> None:
        keys = [
            c.person.key
            for group in (self.development, self.internal, self.temporal)
            for c in group
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("shared participant across partitions")


def quota(n: int, fractions: Sequence[float]) -> list[int]:
    values = np.asarray(fractions, dtype=float)
    if (
        n < 0
        or values.size == 0
        or np.any(values < 0)
        or not np.isclose(values.sum(), 1)
    ):
        raise ValueError("invalid allocation")
    exact = values * n
    floor = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - floor), kind="stable")[: n - floor.sum()]:
        floor[index] += 1
    return [int(x) for x in floor]


def balanced(
    cohort: Sequence[Course],
    sizes: Sequence[int],
    seed: int,
) -> list[tuple[Course, ...]]:
    if any(n < 0 for n in sizes) or sum(sizes) != len(cohort) or not cohort:
        raise ValueError("inconsistent split sizes")
    if len({c.person.key for c in cohort}) != len(cohort):
        raise ValueError("duplicate participant before splitting")
    strata: dict[tuple[str, int], list[Course]] = defaultdict(list)
    for course in sorted(cohort, key=lambda c: c.person.key):
        strata[(course.person.site, int(course.person.end))].append(course)
    rng = np.random.default_rng(seed)
    targets = np.asarray(sizes, dtype=int)
    expected = np.outer(
        [len(group) for group in strata.values()], targets / len(cohort)
    )
    allocations = np.floor(expected).astype(int)
    row_room = np.asarray([len(group) for group in strata.values()]) - allocations.sum(
        axis=1
    )
    col_room = targets - allocations.sum(axis=0)
    while np.any(row_room):
        valid = (row_room[:, None] > 0) & (col_room[None, :] > 0)
        distance = np.where(valid, expected - allocations, -np.inf)
        row, col = np.unravel_index(np.argmax(distance), distance.shape)
        allocations[row, col] += 1
        row_room[row] -= 1
        col_room[col] -= 1
    buckets: list[list[Course]] = [[] for _ in sizes]
    for counts, group in zip(allocations, strata.values()):
        shuffled = rng.permutation(len(group))
        cursor = 0
        for bucket, count in zip(buckets, counts):
            bucket.extend(group[i] for i in shuffled[cursor : cursor + count])
            cursor += count
    return [tuple(sorted(x, key=lambda c: c.person.key)) for x in buckets]


def split(
    cohort: Sequence[Course], seed: int, later_accrual: bool = False
) -> Partition:
    if len(cohort) < 7:
        raise ValueError("insufficient participants for three-way split")
    sizes = (
        [4348, 932, 934]
        if len(cohort) == 6214
        else quota(len(cohort), (0.70, 0.15, 0.15))
    )
    if later_accrual:
        ordered = sorted(cohort, key=lambda c: (c.person.entry_month, c.person.key))
        cut = len(cohort) - sizes[2]
        development, internal = balanced(ordered[:cut], sizes[:2], seed)
        return Partition(development, internal, tuple(ordered[cut:]))
    development, internal, temporal = balanced(cohort, sizes, seed)
    return Partition(development, internal, temporal)


@dataclass(frozen=True)
class Labels:
    fit: tuple[Course, ...]
    calibration: tuple[Course, ...]
    unused: tuple[Course, ...]


def label_budget(
    development: Sequence[Course], proportion: float, calibration: float, seed: int
) -> Labels:
    if not 0 < proportion <= 1 or not 0 < calibration < 1:
        raise ValueError("invalid labelled or calibration fraction")
    total = round(len(development) * proportion)
    if total < 2:
        raise ValueError("label budget requires two or more participants")
    ncal = max(1, min(total - 1, round(total * calibration)))
    fit, cal, unused = balanced(
        development, (total - ncal, ncal, len(development) - total), seed
    )
    return Labels(fit, cal, unused)


def transport(
    courses: Iterable[Course],
    field: Callable[[Course], str],
    held_out: str,
) -> tuple[tuple[Course, ...], tuple[Course, ...]]:
    train: list[Course] = []
    test: list[Course] = []
    for course in courses:
        (test if field(course) == held_out else train).append(course)
    if not train or not test:
        raise ValueError("transport needs source and destination")
    return tuple(train), tuple(test)
