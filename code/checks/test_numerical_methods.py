from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from surveillance.fitting import atomic_target
from surveillance.interval_outcomes import interval_loss
from surveillance.joint import Quadrature
from surveillance.landmark_models import Spline
from surveillance.protocol_audit import review_drift
from surveillance.risk import TimeGrid
from surveillance.selective import ContinuousUpdate
from surveillance.trajectory import kinetics


def test_exact_slope_from_exponential_series() -> None:
    months = (0, 6, 12, 18)
    data = [(m, 5 * math.exp(0.3 * m / 12)) for m in months]
    velocity, doubling = kinetics(data, 18)
    assert velocity == pytest.approx(0.3)
    assert doubling == pytest.approx(math.log(2) / 0.3)
    assert kinetics(data, 31) == (None, None)
    assert kinetics(data, 5) == (None, None)


def test_robust_slope_ignores_isolated_spike() -> None:
    data = [(m, math.exp(m / 24)) for m in range(0, 19, 3)]
    data[3] = (9, 400)
    slope, _ = kinetics(data, 18)
    assert slope == pytest.approx(0.5)


@pytest.mark.parametrize("slope,expected", [(-0.5, 10), (0, 10), (0.01, 10), (3, 0.5)])
def test_doubling_bounds(slope: float, expected: float) -> None:
    series = [(m, math.exp(slope * m / 12)) for m in [0, 3, 6]]
    assert kinetics(series, 6)[1] == pytest.approx(expected)


def test_drift_trigger_requires_event_support() -> None:
    assert not review_drift(0.01, 0.77, 39).low_discrimination
    assert review_drift(0.01, 0.77, 40).low_discrimination
    assert not review_drift(0.029, 0.78, 40).distance_exceeded
    assert review_drift(0.030, None, 0).distance_exceeded


def test_interval_likelihood_matches_direct_probability() -> None:
    a = torch.tensor([[[0.02, 0.01], [0.04, 0.01]]], dtype=torch.double)
    logits = (12 * a).expm1().log().requires_grad_()
    low = torch.tensor([8.0], dtype=torch.double)
    high = torch.tensor([18.0], dtype=torch.double)
    target = torch.tensor([1])
    value = interval_loss(logits, high, target, low, TimeGrid((12, 24)))
    first = math.exp(-0.03 * 8) * (1 - math.exp(-0.03 * 4)) * 2 / 3
    next_mass = math.exp(-0.03 * 12) * (1 - math.exp(-0.05 * 6)) * 4 / 5
    assert value.item() == pytest.approx(-math.log(first + next_mass))
    grad = torch.autograd.grad(value, logits)[0]
    assert bool(torch.isfinite(grad).all())


def test_interval_extending_beyond_grid_contributes_known_survival() -> None:
    rate = np.log(np.expm1(12 * 0.025))
    logits = torch.full((2, 1, 1), rate, dtype=torch.double)
    t = torch.tensor([40, 65], dtype=torch.double)
    low = torch.tensor([18, 0], dtype=torch.double)
    cause = torch.tensor([1, 1])
    assert interval_loss(
        logits, t, cause, low, TimeGrid((24,))
    ).item() == pytest.approx(0.025 * 18 / 2)


def test_serialization_failure_preserves_previous_state(tmp_path: Path) -> None:
    target = tmp_path / "durable"
    target.write_bytes(b"complete")
    with pytest.raises(RuntimeError):
        with atomic_target(target) as temp:
            temp.write_bytes(b"partial")
            raise RuntimeError("interrupted")
    assert target.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [target]


def test_continuous_transition_composes_under_constant_speed() -> None:
    cell = ContinuousUpdate(4)
    values = torch.tensor([[2.0, -1.0, 0.4, -3.0]])
    gate = torch.tensor([[0.5, 2, 1.5, 0]])
    start = cell.transition(values, gate, torch.tensor([0]))
    assert torch.equal(start, values)
    first = cell.transition(values, gate, torch.tensor([3]))
    after = cell.transition(first, gate, torch.tensor([8]))
    expected = values * torch.pow(torch.tensor(2.0), -gate * 11 / 12)
    torch.testing.assert_close(after, expected)
    assert torch.equal(after[:, -1], values[:, -1])


def test_spline_extrapolates_linearly_beyond_boundary_knots() -> None:
    knots = Spline(np.array([0.25, 0.5, 0.75, 1.0]))
    x = np.array([-2, -1, 0, 2, 3, 4])
    basis = knots.basis(x)
    np.testing.assert_allclose(basis[:, 0], x)
    np.testing.assert_array_equal(basis[:3, 1:], np.zeros((3, 2)))
    np.testing.assert_allclose(basis[-1] - basis[-2], basis[-2] - basis[-3])
    constant = Spline.fit(np.ones(5))
    assert constant.basis(x).shape == (6, 1)


def test_random_slope_quadrature_integrates_first_two_moments() -> None:
    nodes = Quadrature.hermite(5)
    w = np.exp(nodes.weights)
    assert w.sum() == pytest.approx(1)
    assert w @ nodes.slope == pytest.approx(0, abs=1e-14)
    assert w @ (nodes.intercept**2) == pytest.approx(1)
    assert w @ (nodes.intercept * nodes.slope) == pytest.approx(0, abs=1e-14)
