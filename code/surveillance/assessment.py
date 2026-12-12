from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any, Callable, Sequence, TypeVar

import numpy as np
from numpy.typing import NDArray

from .calibration import calibration_distance, recalibrate, risk_bins
from .discrimination import (
    brier,
    cluster_interval,
    continuous_nri,
    curve,
    expected_observed,
    net_benefit,
)
from .followup import Censoring, Followup, HorizonSample
from .intensity import Quartiles, adjusted_intensity_odds, gradient
from .landmark_diagnostics import (
    event_contrasts,
    incidence_by_period,
    last_before_upgrade,
    misses_by_grade,
    paired_trajectories,
    threshold_assessment,
)
from .landmark_models import trigger
from .records import Course
from .settings import Protocol
from .trajectory import Landmark, Matrix
from .transport import heterogeneity, subgroup_keys

T = TypeVar("T")


def measured(calculation: Callable[[], T]) -> T | None:
    try:
        return calculation()
    except ValueError as error:
        logging.getLogger(__name__).info("Metric unavailable (%s)", error)
        return None


def auc_interval(
    rows: Followup,
    risk: Matrix,
    horizon: float,
    censor: Censoring,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    def calculate(index: NDArray[np.int64]) -> float:
        sample = HorizonSample.at(rows.take(index), horizon, censor)
        if np.unique(sample.outcome[sample.weight > 0]).size < 2:
            return float("nan")
        return curve(sample, risk[index]).auc

    return asdict(cluster_interval(rows.subject, calculate, seed, draws))


def at_horizon(
    rows: Followup,
    risk: Matrix,
    horizon: float,
    censor: Censoring,
    protocol: Protocol,
    seed: int,
) -> dict[str, Any]:
    sample = HorizonSample.at(rows, horizon, censor)
    ranking = measured(lambda: curve(sample, risk))
    results: dict[str, Any] = {
        "landmarks": len(risk),
        "people": len(np.unique(rows.subject)),
        "known_landmarks": int((sample.weight > 0).sum()),
        "events": int(sample.outcome.sum()),
        "weighted_brier": measured(lambda: brier(sample, risk)),
        "expected_observed": measured(lambda: expected_observed(sample, risk)),
        "calibration": measured(lambda: asdict(recalibrate(sample, risk))),
    }
    if ranking is not None:
        results.update(
            auc=ranking.auc,
            average_precision=ranking.average_precision,
            sensitivity=ranking.at_specificity(protocol.specificity),
        )
        results["auc_interval"] = measured(
            lambda: auc_interval(rows, risk, horizon, censor, protocol.bootstrap, seed)
        )
    else:
        results.update(
            auc=None, average_precision=None, sensitivity=None, auc_interval=None
        )
    bins = risk_bins(sample, risk)
    results["risk_bins"] = [asdict(b) for b in bins]
    results["mean_bin_error"] = measured(lambda: calibration_distance(bins))
    return results


def site_intervals(
    follow: Followup,
    risks: Matrix,
    cohort: Sequence[Course],
    censor: Censoring,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    membership: dict[str, set[int]] = {}
    for course in cohort:
        membership.setdefault(course.person.site, set()).add(course.person.key)
    values, errors = [], []
    reports = {}
    for site, keys in sorted(membership.items()):
        include = np.isin(follow.subject, list(keys))
        if not include.any():
            continue
        rows = follow.take(include)
        report = measured(
            lambda: auc_interval(rows, risks[include], 24, censor, draws, seed)
        )
        reports[site] = {"subjects": len(np.unique(rows.subject)), "interval": report}
        if report is not None and report["standard_error"] > 0:
            values.append(report["point"])
            errors.append(report["standard_error"])
    variation = measured(lambda: asdict(heterogeneity(values, errors)))
    return {
        "sites": reports,
        "sites_with_estimable_variance": len(values),
        "heterogeneity": variation,
    }


def assessment(
    reference: Followup,
    rows: Sequence[Landmark],
    risks: Matrix,
    cohort: Sequence[Course],
    fit: Sequence[Course],
    protocol: Protocol,
    seed: int,
) -> dict[str, Any]:
    times = Followup.from_landmarks(rows)
    if risks.shape != (len(rows), len(protocol.horizons)):
        raise ValueError("risk matrix does not match protocol")
    censor = Censoring.fit(reference)
    result: dict[str, Any] = {}
    for j, h in enumerate(protocol.horizons):
        result[f"month_{h:g}"] = measured(
            lambda: at_horizon(times, risks[:, j], h, censor, protocol, seed)
        )
    primary = risks[:, protocol.horizons.index(24)]
    sample = measured(lambda: HorizonSample.at(times, 24, censor))
    if sample is None:
        result["decision_analysis"] = None
        return result
    result["risk_by_eventual_endpoint"] = [
        asdict(c) for c in event_contrasts(rows, primary, (0, 12, 24))
    ]
    result["paired_risk_change"] = paired_trajectories(rows, primary, 0, 24)
    result["landmark_misses"] = misses_by_grade(
        last_before_upgrade(cohort, rows, primary, protocol.action_threshold)
    )
    result["prespecified_threshold"] = measured(
        lambda: threshold_assessment(
            sample, primary, protocol.action_threshold
        ).statistics()
    )
    result["followup_periods"] = measured(
        lambda: incidence_by_period(rows, primary, censor, 24, (0, 12, 36, 60))
    )
    binary = np.array([trigger(r) for r in rows], dtype=float)
    result["nri_against_trigger"] = measured(
        lambda: continuous_nri(sample, primary, binary)
    )
    result["decision_curve"] = (
        [
            {
                "threshold": float(h),
                "model": net_benefit(sample, primary, h),
                "fixed_trigger": net_benefit(sample, binary, h),
                "all": net_benefit(sample, np.ones_like(primary), h),
                "none": 0.0,
            }
            for h in np.linspace(0.05, 0.40, 36)
        ]
        if np.any(sample.weight)
        else []
    )
    if len(fit) < 4:
        result["intensity"] = None
        return result
    cuts = Quartiles.fit(fit)
    grouped = subgroup_keys(cohort, cuts)
    subgroups = {}
    for name, keys in grouped.items():
        mask = np.isin(times.subject, list(keys))
        if mask.any():
            subgroups[name] = measured(
                lambda: curve(
                    HorizonSample.at(times.take(mask), 24, censor), primary[mask]
                ).auc
            )
    result["subgroup_auc"] = subgroups
    result["site_intervals"] = site_intervals(
        times, primary, cohort, censor, protocol.bootstrap, seed
    )
    entry = {r.key: float(p) for r, p in zip(rows, primary) if r.month == 0}
    ages = {r.key: r.static[0] * 10 + 65 for r in rows if r.month == 0}
    result["intensity"] = [asdict(s) for s in gradient(cohort, entry, cuts)]
    result["adjusted_intensity_or"] = measured(
        lambda: adjusted_intensity_odds(cohort, entry, cuts, ages)
    )
    return result
