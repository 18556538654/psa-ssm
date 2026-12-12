from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .risk import TimeGrid, intensities, negative_log_likelihood


def interval_loss(
    log_rates: Tensor, time: Tensor, cause: Tensor, lower: Tensor, grid: TimeGrid
) -> Tensor:
    if lower.shape != time.shape or torch.any((lower < 0) | (lower > time)):
        raise ValueError("invalid interval event bounds")
    interval = (cause == 1) & (time <= grid.ends[-1])
    wide = (cause == 1) & (time > grid.ends[-1])
    if torch.any(interval & (lower >= time)):
        raise ValueError("interval events need distinct observation times")
    ordinary = ~interval
    n = time.numel()
    total = log_rates.new_zeros(())
    if torch.any(ordinary):
        clipped = torch.where(wide, lower, time)
        event = torch.where(wide, 0, cause)
        informative = ordinary & (clipped > 0)
        if torch.any(informative):
            mean = negative_log_likelihood(
                log_rates[informative], clipped[informative], event[informative], grid
            )
            total = total + mean * informative.sum()
    if torch.any(interval):
        rates = intensities(log_rates[interval])
        hazard = rates.sum(-1)
        past = grid.exposure(lower[interval])
        spent = grid.exposure(time[interval]) - past
        full = grid.exposure(torch.full_like(time[interval], grid.ends[-1]))
        cumulative = torch.cumsum(full * hazard, 1)
        prior = F.pad(cumulative[:, :-1], (1, 0))
        increment = -torch.expm1(-hazard * spent)
        log_share = rates[:, :, 0].log() - hazard.log()
        floor = torch.finfo(increment.dtype).tiny
        mass = (
            log_share
            - prior
            - hazard * past
            + torch.log(torch.clamp_min(increment, floor))
        )
        mass = mass.masked_fill(spent == 0, -torch.inf)
        total = total - torch.logsumexp(mass, 1).sum()
    return total / n
