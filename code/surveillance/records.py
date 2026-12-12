from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, fields
from enum import IntEnum, StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator


class End(IntEnum):
    CENSORED = 0
    UPGRADE = 1
    TREATMENT = 2


class Order(StrEnum):
    SCHEDULED = "scheduled"
    FOR_CAUSE = "for_cause"
    RISING_PSA_IMAGE = "rising_psa_image"
    CONFIRMATORY = "confirmatory"
    PROTOCOL_BIOPSY = "protocol_biopsy"
    IMAGE_PROMPTED = "image_prompted"


def number(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite measurement")
    return result


def required(value: str) -> float:
    result = number(value)
    if result is None:
        raise ValueError("required number is missing")
    return result


def whole(value: str) -> int | None:
    result = number(value)
    if result is None:
        return None
    if result != int(result):
        raise ValueError("integer measurement expected")
    return int(result)


def in_range(value: float | None, lower: float, upper: float, name: str) -> None:
    if value is not None and not lower <= value <= upper:
        raise ValueError(f"{name} outside permitted range")


@dataclass(frozen=True)
class Person:
    key: int
    site: str
    region: str
    entry_month: float
    age: float | None
    entry_grade: int
    end_month: float
    end: End

    def __post_init__(self) -> None:
        if self.key < 0 or not self.site or not self.region:
            raise ValueError("incomplete subject key or grouping")
        if not math.isfinite(self.entry_month):
            raise ValueError("invalid accrual time")
        if not math.isfinite(self.end_month) or self.end_month <= 0:
            raise ValueError("positive follow-up required")
        if self.entry_grade not in (1, 2):
            raise ValueError("entry must be grade group 1 or 2")
        in_range(self.age, 0, 120, "age")

    @classmethod
    def parse(cls, row: dict[str, str]) -> Person:
        return cls(
            int(row["key"]),
            row["site"],
            row["region"],
            required(row["entry_month"]),
            number(row["age"]),
            int(row["entry_grade"]),
            required(row["end_month"]),
            End(int(row["end"])),
        )


@dataclass(frozen=True)
class Visit:
    month: float
    orders: tuple[Order, ...]
    psa: float | None = None
    volume: float | None = None
    cores: int | None = None
    involvement: float | None = None
    image_score: int | None = None
    lesions_ge3: int | None = None
    diameter_mm: float | None = None
    biopsy_grade: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.month) or self.month < 0:
            raise ValueError("invalid visit month")
        if len(set(self.orders)) != len(self.orders):
            raise ValueError("duplicate order within an encounter")
        for name in ("psa", "volume"):
            value = getattr(self, name)
            if value is not None and (value <= 0 or not math.isfinite(value)):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("cores", "lesions_ge3", "diameter_mm"):
            value = getattr(self, name)
            if value is not None and (value < 0 or not math.isfinite(value)):
                raise ValueError(f"{name} must be finite and nonnegative")
        in_range(self.image_score, 1, 5, "image_score")
        in_range(self.biopsy_grade, 1, 5, "biopsy_grade")
        in_range(self.involvement, 0, 100, "involvement")

    @property
    def has_image(self) -> bool:
        return any(
            x is not None
            for x in (self.image_score, self.lesions_ge3, self.diameter_mm)
        )

    @property
    def has_biopsy(self) -> bool:
        return any(
            x is not None for x in (self.cores, self.involvement, self.biopsy_grade)
        )

    @classmethod
    def parse(cls, row: dict[str, str]) -> Visit:
        orders = tuple(Order(o) for o in row["orders"].split("|") if o)
        return cls(
            required(row["month"]),
            orders,
            number(row["psa"]),
            number(row["volume"]),
            whole(row["cores"]),
            number(row["involvement"]),
            whole(row["image_score"]),
            whole(row["lesions_ge3"]),
            number(row["diameter_mm"]),
            whole(row["biopsy_grade"]),
        )


@dataclass(frozen=True)
class Course:
    person: Person
    visits: tuple[Visit, ...]

    def __post_init__(self) -> None:
        if not self.visits or self.visits[0].month != 0:
            raise ValueError("an entry encounter at month zero is required")
        for earlier, later in zip(self.visits, self.visits[1:]):
            if later.month <= earlier.month:
                raise ValueError("encounters must have unique increasing times")
        if self.visits[-1].month > self.person.end_month:
            raise ValueError("encounter after surveillance ended")
        upgrades = [
            v.month
            for v in self.visits
            if v.biopsy_grade is not None and v.biopsy_grade > self.person.entry_grade
        ]
        if self.person.end == End.UPGRADE:
            if upgrades != [self.person.end_month]:
                raise ValueError(
                    "endpoint must equal the first grade-increasing biopsy"
                )
        elif upgrades:
            raise ValueError("unrecorded upgrade in history")

    def prefix(self, month: float) -> tuple[Visit, ...]:
        if not 0 <= month < self.person.end_month:
            raise ValueError("landmark outside at-risk follow-up")
        return tuple(v for v in self.visits if v.month <= month)


def rows(path: Path, expected: set[str]) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(expected)
            or set(reader.fieldnames) != expected
        ):
            raise ValueError(f"incorrect columns in {path.name}")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"ragged row in {path.name}")
            yield row


def read_cohort(directory: Path) -> list[Course]:
    subjects: dict[int, Person] = {}
    histories: dict[int, list[Visit]] = {}
    for row in rows(directory / "followup.csv", {f.name for f in fields(Person)}):
        person = Person.parse(row)
        if person.key in subjects:
            raise ValueError("duplicate participant")
        subjects[person.key] = person
        histories[person.key] = []
    if not subjects:
        raise ValueError("empty cohort")
    for row in rows(
        directory / "encounters.csv", {"key", *(f.name for f in fields(Visit))}
    ):
        key = int(row["key"])
        if key not in histories:
            raise ValueError("encounter has no follow-up record")
        histories[key].append(Visit.parse(row))
    return [
        Course(person, tuple(sorted(histories[key], key=lambda v: v.month)))
        for key, person in sorted(subjects.items())
    ]


def write_cohort(courses: Iterable[Course], directory: Path) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory.name)
    with TemporaryDirectory(dir=directory.parent) as staging:
        staged = Path(staging) / "cohort"
        staged.mkdir()
        write_tables(courses, staged)
        staged.rename(directory)


def write_tables(courses: Iterable[Course], directory: Path) -> None:
    with (directory / "followup.csv").open("x", newline="", encoding="utf-8") as people:
        with (directory / "encounters.csv").open(
            "x", newline="", encoding="utf-8"
        ) as visits:
            p = csv.DictWriter(people, [f.name for f in fields(Person)])
            v = csv.DictWriter(visits, ["key", *(f.name for f in fields(Visit))])
            p.writeheader()
            v.writeheader()
            seen: set[int] = set()
            for course in courses:
                key = course.person.key
                if key in seen:
                    raise ValueError("duplicate participant")
                seen.add(key)
                p.writerow(asdict(course.person))
                for visit in course.visits:
                    values = asdict(visit)
                    values["orders"] = "|".join(visit.orders)
                    v.writerow({"key": key, **values})
