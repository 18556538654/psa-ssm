from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TimeGrid:
    ends: tuple[float, ...] = (12.0, 24.0, 36.0, 48.0, 60.0)

    def __post_init__(self) -> None:
        previous = 0.0
        for end in self.ends:
            if not previous < end < float("inf"):
                raise ValueError("increasing positive finite endpoints required")
            previous = end
        if not self.ends:
            raise ValueError("empty horizon grid")

    def tensor(self, like: Tensor) -> Tensor:
        return like.new_tensor(self.ends)

    def exposure(self, times: Tensor) -> Tensor:
        upper = self.tensor(times)
        lower = F.pad(upper[:-1], (1, 0))
        return torch.minimum((times[:, None] - lower).clamp_min(0), upper - lower)


def intensities(log_rates: Tensor) -> Tensor:
    return F.softplus(log_rates) / 12 + torch.finfo(log_rates.dtype).tiny


def negative_log_likelihood(
    log_rates: Tensor,
    time: Tensor,
    cause: Tensor,
    grid: TimeGrid,
) -> Tensor:
    if (
        log_rates.ndim != 3
        or log_rates.shape[1] != len(grid.ends)
        or log_rates.shape[2] not in (1, 2)
    ):
        raise ValueError("invalid rate tensor")
    if (
        time.ndim != 1
        or time.shape != cause.shape
        or time.shape[0] != log_rates.shape[0]
    ):
        raise ValueError("follow-up and rates are misaligned")
    if not torch.all(torch.isfinite(time) & (time > 0)) or not torch.all(
        (cause >= 0) & (cause <= 2)
    ):
        raise ValueError("invalid endpoint")
    rates = intensities(log_rates)
    end = grid.tensor(time)
    bin_index = torch.searchsorted(end, time.contiguous()).clamp_max(len(grid.ends) - 1)
    observed = (cause > 0) & (cause <= rates.shape[-1]) & (time <= end[-1])
    chosen = rates[
        torch.arange(len(time), device=time.device),
        bin_index,
        (cause - 1).clamp(0, rates.shape[-1] - 1),
    ]
    cumulative = (rates.sum(-1) * grid.exposure(time)).sum(-1)
    return (cumulative - torch.where(observed, chosen.log(), 0.0)).mean()


def incidence(log_rates: Tensor, grid: TimeGrid, horizons: Sequence[float]) -> Tensor:
    if len(grid.ends) != log_rates.shape[1]:
        raise ValueError("grid and hazard head disagree")
    if not horizons or any(not 0 <= h <= grid.ends[-1] for h in horizons):
        raise ValueError("horizons outside the learned grid")
    hazards = intensities(log_rates)
    total = hazards.sum(-1)
    exposures = grid.exposure(log_rates.new_tensor(horizons))
    mass = total[:, None, :] * exposures[None, :, :]
    accumulated = torch.cumsum(mass, dim=-1)
    previous = F.pad(accumulated[:, :, :-1], (1, 0))
    failure = torch.exp(-previous) * -torch.expm1(-mass)
    shares = hazards / total.unsqueeze(-1)
    return torch.einsum("bht,btc->bhc", failure, shares)


def first_crossing(log_rates: Tensor, grid: TimeGrid, threshold: float) -> Tensor:
    if not 0 < threshold < 1:
        raise ValueError("crossing level outside probability range")
    rates = intensities(log_rates)
    total = rates.sum(-1)
    end = grid.tensor(rates)
    begins = F.pad(end[:-1], (1, 0))
    death = total * (end - begins)
    survival = torch.exp(-F.pad(torch.cumsum(death, 1)[:, :-1], (1, 0)))
    weight = survival * rates[..., 0] / total
    cumul = torch.cumsum(weight * -torch.expm1(-death), dim=1)
    reached = cumul >= threshold
    i = reached.long().argmax(1)
    row = torch.arange(len(i), device=i.device)
    prior = F.pad(cumul[:, :-1], (1, 0))
    fraction = (threshold - prior[row, i]) / weight[row, i].clamp_min(
        torch.finfo(weight.dtype).tiny
    )
    elapsed = (
        -torch.log1p(-fraction.clamp(0, 1 - torch.finfo(weight.dtype).eps))
        / total[row, i]
    )
    return torch.where(reached.any(1), begins[i] + elapsed, torch.inf)


class HazardHead(nn.Module):
    def __init__(self, width: int, grid: TimeGrid, competing: bool) -> None:
        super().__init__()
        self.count = len(grid.ends)
        self.causes = 2 if competing else 1
        self.projection = nn.Linear(width, self.count * self.causes)

    def forward(self, state: Tensor) -> Tensor:
        rates: Tensor = self.projection(state)
        return rates.reshape(-1, self.count, self.causes)
