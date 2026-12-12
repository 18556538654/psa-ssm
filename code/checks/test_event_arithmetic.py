from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from surveillance.risk import (
    TimeGrid,
    first_crossing,
    incidence,
    negative_log_likelihood,
)


def encoded_rates(rates: list[list[float]]) -> torch.Tensor:
    return torch.tensor(np.log(np.expm1(12 * np.array(rates))), dtype=torch.double)[
        None
    ]


def test_piecewise_likelihood_by_hand() -> None:
    grid = TimeGrid((6, 18))
    rates = encoded_rates([[0.02, 0.01], [0.04, 0.02]]).repeat(5, 1, 1)
    times = torch.tensor([2, 6, 13, 18, 30], dtype=torch.double)
    cause = torch.tensor([0, 1, 2, 2, 1])
    expected = [
        2 * 0.03,
        6 * 0.03 - math.log(0.02),
        6 * 0.03 + 7 * 0.06 - math.log(0.02),
        6 * 0.03 + 12 * 0.06 - math.log(0.02),
        6 * 0.03 + 12 * 0.06,
    ]
    assert negative_log_likelihood(rates, times, cause, grid).item() == pytest.approx(
        sum(expected) / len(expected)
    )


def test_single_cause_censors_treatment() -> None:
    grid = TimeGrid((24,))
    rates = encoded_rates([[0.025]]).repeat(3, 1, 1)
    time = torch.tensor([10, 2, 4], dtype=torch.double)
    event = torch.tensor([1, 2, 0])
    expected = (0.025 * 16 - math.log(0.025)) / 3
    assert negative_log_likelihood(rates, time, event, grid).item() == pytest.approx(
        expected
    )


def test_cumulative_incidence_matches_integrated_density() -> None:
    boundaries = (5, 18, 60)
    a = [0.010, 0.022, 0.032]
    b = [0.015, 0.030, 0.024]
    grid = TimeGrid(boundaries)
    horizons = [0, 1, 5, 9, 18, 34, 60]
    predictions = incidence(
        encoded_rates([list(t) for t in zip(a, b)]), grid, horizons
    )[0].numpy()
    for i, h in enumerate(horizons):
        points = [t for t in boundaries[:-1] if t < h]
        for j, rates in enumerate([a, b]):

            def density(t: float) -> float:
                spent = 0.0
                previous = 0.0
                for k, end in enumerate(boundaries):
                    spent += (a[k] + b[k]) * max(0, min(t, end) - previous)
                    if t <= end:
                        return rates[k] * math.exp(-spent)
                    previous = end
                raise ValueError("quadrature outside time support")

            reference = quad(density, 0, h, points=points)[0]
            assert predictions[i, j] == pytest.approx(reference, abs=1e-11)
    assert np.all(np.diff(predictions, axis=0) >= 0)
    assert np.all(predictions.sum(1) < 1)


def test_crossing_at_boundary_and_unreachable_level() -> None:
    rates = encoded_rates([[0.02, 0.03], [0.04, 0.01]])
    grid = TimeGrid((12, 60))
    at_twelve = 0.4 * -math.expm1(-0.6)
    assert first_crossing(rates, grid, at_twelve).item() == pytest.approx(12)
    second = at_twelve + math.exp(-0.6) * 0.8 * -math.expm1(-0.05 * 14)
    assert first_crossing(rates, grid, second).item() == pytest.approx(26)
    assert math.isinf(first_crossing(rates, grid, 0.99).item())


def test_gradient_matches_central_difference() -> None:
    grid = TimeGrid((12, 24))
    base = np.array([[-1.4, 0.1], [-0.6, 0.6]], dtype=float)
    logits = torch.tensor(base, dtype=torch.double).unsqueeze(0).requires_grad_()
    times = torch.tensor([17.0], dtype=torch.double)
    cause = torch.tensor([2])
    loss = negative_log_likelihood(logits, times, cause, grid)
    derivative = torch.autograd.grad(loss, logits)[0][0].numpy()

    def reference(x: np.ndarray) -> float:
        hazards = np.logaddexp(x, 0) / 12
        survival_cost = hazards[0].sum() * 12 + hazards[1].sum() * 5
        return float(survival_cost - math.log(hazards[1, 1]))

    for row in range(2):
        for column in range(2):
            delta = np.zeros_like(base)
            delta[row, column] = 1e-5
            numeric = (reference(base + delta) - reference(base - delta)) / 2e-5
            assert derivative[row, column] == pytest.approx(numeric, abs=1e-8)


@pytest.mark.parametrize("boundaries", [(), (0,), (12, 12), (24, 12), (float("inf"),)])
def test_grid_rejects_invalid_support(boundaries: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        TimeGrid(boundaries)


def test_extreme_censoring_and_small_intensities_stay_finite() -> None:
    rates = torch.tensor([[[-100.0, 5.0]]], dtype=torch.double, requires_grad=True)
    grid = TimeGrid((60,))
    time = torch.tensor([10.0], dtype=torch.double)
    cause = torch.tensor([1])
    loss = negative_log_likelihood(rates, time, cause, grid)
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.autograd.grad(loss, rates)[0]).all()
    result = incidence(rates, grid, [0, 60])
    assert result[0, 0].sum() == 0
    assert result[0, 1, 1] > 0.99
