from __future__ import annotations

import csv
from dataclasses import asdict, fields
from pathlib import Path
from typing import Sequence

from .fitting import atomic_target
from .followup import Followup
from .risk_tables import PairedTable, Prediction, predictions
from .trajectory import Landmark, Matrix


def write_predictions(
    path: Path,
    rows: Sequence[Landmark],
    risk: Matrix,
    horizons: Sequence[float],
    model: str,
) -> None:
    if risk.shape != (len(rows), len(horizons)) or not rows:
        raise ValueError("expected one probability per landmark and horizon")
    if len(set(horizons)) != len(horizons):
        raise ValueError("repeated evaluation horizon")
    seen: set[tuple[int, float]] = set()
    with atomic_target(path) as temp:
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, [f.name for f in fields(Prediction)])
            writer.writeheader()
            for row, values in zip(rows, risk):
                key = (row.key, row.month)
                if key in seen:
                    raise ValueError("duplicate landmark")
                seen.add(key)
                for h, value in zip(horizons, values):
                    item = Prediction(
                        row.key,
                        row.month,
                        row.remaining,
                        row.cause,
                        h,
                        model,
                        float(value),
                    )
                    writer.writerow(asdict(item))


def write_reference(path: Path, rows: Followup) -> None:
    with atomic_target(path) as temp:
        with temp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("subject", "time", "cause"))
            writer.writerows(zip(rows.subject, rows.time, rows.cause))


def combine_ledgers(paths: Sequence[Path], output: Path) -> None:
    if len(paths) < 2:
        raise ValueError("supply at least two prediction ledgers")
    combined = []
    models: set[str] = set()
    for path in paths:
        if path.resolve() == output.resolve():
            raise ValueError("combined ledger must be a new destination")
        entries = predictions(path)
        names = {p.model for p in entries}
        if names.intersection(models):
            raise ValueError("experiment names must distinguish the paired models")
        models.update(names)
        combined.extend(entries)
    for horizon in {p.horizon for p in combined}:
        table = PairedTable.align(combined, horizon)
        if set(table.models) != models:
            raise ValueError("a model is missing an evaluation horizon")
    columns = [f.name for f in fields(Prediction)]
    with atomic_target(output) as temp:
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            for item in combined:
                writer.writerow(asdict(item))
