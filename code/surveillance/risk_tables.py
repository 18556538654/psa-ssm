from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .assessment import measured
from .calibration import RiskInterval, recalibrate
from .discrimination import (
    Recalibration,
    brier,
    continuous_nri,
    curve,
    delong,
    expected_observed,
)
from .followup import Censoring, Followup, HorizonSample
from .trajectory import Matrix
from .transport import paired_auc_interval


@dataclass(frozen=True)
class Prediction:
    subject: int
    landmark: float
    followup: float
    cause: int
    horizon: float
    model: str
    risk: float

    def __post_init__(self) -> None:
        if self.subject < 0 or self.cause not in (0, 1, 2):
            raise ValueError("invalid evaluation identifier or cause")
        times = (self.landmark, self.followup, self.horizon)
        if (
            not all(np.isfinite(t) for t in times)
            or self.landmark < 0
            or min(self.followup, self.horizon) <= 0
        ):
            raise ValueError("invalid assessment time")
        if not self.model.strip() or not 0 <= self.risk <= 1:
            raise ValueError("missing model name or invalid risk")

    @property
    def key(self) -> tuple[int, float]:
        return self.subject, self.landmark


def predictions(path: Path) -> list[Prediction]:
    columns = {"subject", "landmark", "followup", "cause", "horizon", "model", "risk"}
    result = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(columns)
            or set(reader.fieldnames) != columns
        ):
            raise ValueError("invalid prediction ledger columns")
        for row in reader:
            result.append(
                Prediction(
                    int(row["subject"]),
                    float(row["landmark"]),
                    float(row["followup"]),
                    int(row["cause"]),
                    float(row["horizon"]),
                    row["model"],
                    float(row["risk"]),
                )
            )
    if not result:
        raise ValueError("prediction ledger is empty")
    return result


@dataclass(frozen=True)
class PairedTable:
    survival: Followup
    month: Matrix
    models: dict[str, Matrix]
    horizon: float

    @classmethod
    def align(cls, entries: Iterable[Prediction], horizon: float) -> PairedTable:
        columns: dict[str, dict[tuple[int, float], float]] = {}
        endpoints: dict[tuple[int, float], tuple[float, int]] = {}
        for p in entries:
            if p.horizon != horizon:
                continue
            column = columns.setdefault(p.model, {})
            if p.key in column:
                raise ValueError("repeated prediction for the same model and landmark")
            endpoint = (p.followup, p.cause)
            if p.key in endpoints and endpoint != endpoints[p.key]:
                raise ValueError("models disagree on follow-up at a shared landmark")
            endpoints[p.key] = endpoint
            column[p.key] = p.risk
        if not endpoints:
            raise ValueError("no rows at requested horizon")
        keys = sorted(endpoints)
        if any(set(column) != set(keys) for column in columns.values()):
            raise ValueError("paired estimates require identical landmark populations")
        ids = [k[0] for k in keys]
        month = np.array([k[1] for k in keys])
        time = [endpoints[k][0] for k in keys]
        cause = [endpoints[k][1] for k in keys]
        survival = Followup.arrays(ids, time, cause)
        return cls(
            survival,
            month,
            {
                name: np.array([column[k] for k in keys])
                for name, column in columns.items()
            },
            horizon,
        )

    def select(self, subjects: set[int]) -> PairedTable:
        mask = np.isin(self.survival.subject, list(subjects))
        if not mask.any():
            raise ValueError("selected group has no predictions")
        return PairedTable(
            self.survival.take(mask),
            self.month[mask],
            {k: v[mask] for k, v in self.models.items()},
            self.horizon,
        )

    def entry(self) -> PairedTable:
        mask = self.month == 0
        if not mask.any():
            raise ValueError("entry landmarks absent")
        return PairedTable(
            self.survival.take(mask),
            self.month[mask],
            {k: v[mask] for k, v in self.models.items()},
            self.horizon,
        )


def compare_models(
    table: PairedTable, censoring: Censoring, primary: str, seed: int, draws: int
) -> dict[str, Any]:
    if primary not in table.models or len(table.models) < 2:
        raise ValueError("comparison requires the named model and a comparator")
    sample = HorizonSample.at(table.survival, table.horizon, censoring)
    score = table.models[primary]
    main = curve(sample, score).auc
    rows: dict[str, Any] = {}
    strongest = -np.inf
    best_name = None
    for name, other in table.models.items():
        if name == primary:
            continue
        ranking = curve(sample, other)
        if ranking.auc > strongest:
            strongest, best_name = ranking.auc, name
        delta = measured(
            lambda: asdict(
                paired_auc_interval(
                    table.survival, score, other, censoring, table.horizon, seed, draws
                )
            )
        )
        rows[name] = {
            "comparator_auc": ranking.auc,
            "paired_delta_ci": delta,
            "continuous_nri": continuous_nri(sample, score, other),
            "brier_difference": brier(sample, score) - brier(sample, other),
        }
    return {
        "primary_auc": main,
        "strongest_comparator": best_name,
        "margin": float(main - strongest),
        "meets_auc_criterion": main >= 0.80,
        "meets_margin_criterion": main - strongest >= 0.03,
        "comparisons": rows,
    }


def independent_delong(table: PairedTable, first: str, second: str) -> dict[str, float]:
    entry = table.entry()
    if len(np.unique(entry.survival.subject)) != len(entry.month):
        raise ValueError("DeLong requires independent participants")
    time, cause = entry.survival.time, entry.survival.cause
    if np.any((cause == 0) & (time < table.horizon)):
        raise ValueError("ordinary paired DeLong requires complete horizon outcomes")
    y = ((time <= table.horizon) & (cause == 1)).astype(float)
    result = delong(y, entry.models[first], entry.models[second])
    return asdict(result)


@dataclass(frozen=True)
class TransportCalibration:
    calibration: Recalibration
    participants: frozenset[int]
    horizon: float
    model: str

    @classmethod
    def fit(
        cls, reference: PairedTable, censor: Censoring, model: str
    ) -> TransportCalibration:
        sample = HorizonSample.at(reference.survival, reference.horizon, censor)
        calibration = recalibrate(sample, reference.models[model])
        return cls(
            calibration,
            frozenset(int(i) for i in reference.survival.subject),
            reference.horizon,
            model,
        )

    def assess(self, target: PairedTable, censor: Censoring) -> dict[str, Any]:
        if self.participants.intersection(int(i) for i in target.survival.subject):
            raise ValueError("external calibration and evaluation participants overlap")
        if target.horizon != self.horizon:
            raise ValueError("calibration horizon changed")
        sample = HorizonSample.at(target.survival, target.horizon, censor)
        risk = target.models[self.model]
        updated = self.calibration.apply(risk)
        results: dict[str, Any] = {"fitted_parameters": asdict(self.calibration)}
        for label, p in [("before", risk), ("after", updated)]:
            results[label] = {
                "auc": measured(lambda: curve(sample, p).auc),
                "expected_observed": measured(lambda: expected_observed(sample, p)),
                "brier": measured(lambda: brier(sample, p)),
                "calibration": measured(lambda: asdict(recalibrate(sample, p))),
            }
        return results


@dataclass(frozen=True)
class ReferenceRisk:
    subject: int
    estimated: float
    reference: float
    scale: float

    def __post_init__(self) -> None:
        if (
            self.subject < 0
            or not 0 <= self.estimated <= 1
            or not 0 <= self.reference <= 1
        ):
            raise ValueError("invalid reference probability record")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("invalid conformal scale")


def interval_study(
    calibration: Sequence[ReferenceRisk],
    held_out: Mapping[str, Sequence[ReferenceRisk]],
    fit_keys: Sequence[int],
    level: float,
) -> dict[str, Any]:
    interval = RiskInterval.fit(
        [r.estimated for r in calibration],
        [r.reference for r in calibration],
        [r.subject for r in calibration],
        fit_keys,
        level,
        [r.scale for r in calibration],
    )
    occupied = set(fit_keys) | {r.subject for r in calibration}
    results: dict[str, Any] = {}
    for name, group in held_out.items():
        keys = [r.subject for r in group]
        if occupied.intersection(keys) or len(set(keys)) != len(keys):
            raise ValueError(
                "interval cohorts must contain distinct independent participants"
            )
        occupied.update(keys)
        p = np.array([r.estimated for r in group])
        truth = [r.reference for r in group]
        scale = [r.scale for r in group]
        coverage, width = interval.assess(p, truth, keys, scale)
        low, high = interval.bounds(p, scale)
        limits = np.quantile(p, (0.1, 0.9))
        results[name] = {
            "subjects": len(group),
            "coverage": coverage,
            "median_width": width,
            "low_decile_width": float(np.median((high - low)[p <= limits[0]])),
            "high_decile_width": float(np.median((high - low)[p >= limits[1]])),
            "within_three_points": abs(coverage - level) <= 0.03 + 1e-12,
        }
    return results
