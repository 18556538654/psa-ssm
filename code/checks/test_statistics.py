from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from surveillance.calibration import (
    calibration_distance,
    recalibrate,
    risk_bins,
)
from surveillance.discrimination import (
    continuous_nri,
    curve,
    delong,
    net_benefit,
)
from surveillance.followup import HorizonSample
from surveillance.transport import heterogeneity


def test_tied_weighted_auc_matches_enumerated_pairs() -> None:
    risk = np.array([0.7, 0.7, 0.4, 0.2, 0.2, 0.5])
    y = np.array([1, 0, 0, 1, 0, 1])
    w = np.array([2, 3, 4, 1, 2, 0.0])
    sample = HorizonSample(y, w, len(y))
    numerator = denominator = 0.0
    for i in np.flatnonzero(y):
        for j in np.flatnonzero(1 - y):
            mass = w[i] * w[j]
            numerator += mass * (int(risk[i] > risk[j]) + 0.5 * int(risk[i] == risk[j]))
            denominator += mass
    metric = curve(sample, risk)
    assert metric.auc == pytest.approx(numerator / denominator)
    assert metric.average_precision == pytest.approx(
        average_precision_score(y, risk, sample_weight=w)
    )
    assert metric.at_specificity(1) == 0


def test_nri_and_decision_curve_direct_counts() -> None:
    y = np.array([1, 1, 0, 0, 0])
    scores = np.array([0.8, 0.2, 0.6, 0.4, 0.3])
    sample = HorizonSample(y, np.ones(5), 5)
    assert net_benefit(sample, scores, 0.5) == pytest.approx(0)
    assert net_benefit(sample, scores, 0.8) == pytest.approx(0.2)
    assert continuous_nri(sample, scores, [0.7, 0.2, 0.7, 0.4, 0.4]) == pytest.approx(
        0.5 + 2 / 3
    )


def test_calibration_parametrization_recovers_known_log_odds() -> None:
    logits = np.array([-2, -1, 0, 1, 2], dtype=float)
    p = 1 / (1 + np.exp(-logits))
    expected = 1 / (1 + np.exp(-(0.25 + 0.7 * logits)))
    risks = np.tile(p, 2)
    weights = np.r_[expected, 1 - expected]
    y = np.r_[np.ones(5), np.zeros(5)]
    sample = HorizonSample(y, weights, 10)
    calibration = recalibrate(sample, risks)
    assert calibration.intercept == pytest.approx(0.25, abs=1e-5)
    assert calibration.slope == pytest.approx(0.7, abs=1e-5)
    np.testing.assert_allclose(calibration.apply(p), expected, atol=1e-6)
    assert curve(sample, calibration.apply(risks)).auc == pytest.approx(
        curve(sample, risks).auc
    )


def test_bin_errors_do_not_split_tied_predictions() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.25, 0.25, 0.75, 0.75])
    bins = risk_bins(HorizonSample(y, np.ones(4), 4), p, 10)
    assert [b.size for b in bins] == [2, 2]
    assert [b.observed for b in bins] == [0, 1]
    assert calibration_distance(bins) == pytest.approx(0.25)


def test_paired_delong_order_and_uncertainty() -> None:
    y = [1, 0, 1, 1, 0, 0, 1, 0]
    a = [0.8, 0.9, 0.3, 0.4, 0.4, 0.1, 0.75, 0.5]
    b = [0.3, 0.6, 0.4, 0.6, 0.4, 0.1, 0.5, 0.5]
    result = delong(y, a, b)
    assert result.difference == pytest.approx(roc_auc_score(y, a) - roc_auc_score(y, b))
    reverse = delong(y, b, a)
    assert result.p_value == pytest.approx(reverse.p_value)
    assert result.standard_error == pytest.approx(reverse.standard_error)
    identical = delong(y, b, b)
    assert identical.p_value == 1
    assert identical.standard_error == 0


def test_heterogeneity_equal_effect_and_heterogeneous_sites() -> None:
    assert heterogeneity([0.8, 0.8], [0.01, 0.02]).i_squared == 0
    value = heterogeneity([0.6, 0.8, 1.0], [0.1] * 3)
    assert value.q == pytest.approx(8)
    assert value.degrees == 2
    assert value.i_squared == pytest.approx(0.75)
