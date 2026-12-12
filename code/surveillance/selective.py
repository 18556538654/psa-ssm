from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .records import Order
from .risk import HazardHead, TimeGrid
from .trajectory import IMAGE, KINETICS, VALUES, Batch


@dataclass(frozen=True)
class Architecture:
    width: int = 32
    depth: int = 2
    use_actions: bool = True
    use_masks: bool = True
    gap_step: bool = True
    imaging: bool = True
    kinetics: bool = True
    competing: bool = True

    def __post_init__(self) -> None:
        if self.width < 1 or self.depth < 1:
            raise ValueError("invalid state dimension")


class FourChannels(nn.Module):
    kept_values: Tensor

    def __init__(self, options: Architecture) -> None:
        super().__init__()
        width = options.width
        self.options = options
        self.observation = nn.Linear(len(VALUES), width)
        self.missing = nn.Linear(len(VALUES), width, bias=False)
        self.orders = nn.Linear(len(Order), width, bias=False)
        self.intervals = nn.Linear(4, width, bias=False)
        self.entry = nn.Linear(3, width)
        keep = torch.ones(len(VALUES))
        if not options.imaging:
            keep[list(IMAGE)] = 0
        if not options.kinetics:
            keep[list(KINETICS)] = 0
        self.register_buffer("kept_values", keep)
        self.norm = nn.LayerNorm(width)

    def forward(self, batch: Batch) -> Tensor:
        values = batch.values * self.kept_values
        observed = self.observation(values)
        missing = self.missing((1 - batch.measured) * self.kept_values)
        orders = self.orders(batch.actions)
        intervals = batch.gaps.sign() * batch.gaps.abs().log1p()
        embedding = (
            observed + self.intervals(intervals) + self.entry(batch.static)[:, None]
        )
        if self.options.use_actions:
            embedding = embedding + orders
        if self.options.use_masks:
            embedding = embedding + missing
        normalized: Tensor = self.norm(embedding)
        return normalized


class ContinuousUpdate(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.content = nn.Linear(width, width)
        self.retain = nn.Linear(width, width)
        self.speed = nn.Linear(width, width)
        self.read = nn.Linear(width, width)
        self.decay = nn.Parameter(torch.zeros(width))
        self.norm = nn.LayerNorm(width)

    def transition(self, state: Tensor, speed: Tensor, elapsed: Tensor) -> Tensor:
        exponent = F.softplus(self.decay) * speed * elapsed[:, None] / 12
        return state * torch.exp(-exponent)

    def forward(
        self,
        sequence: Tensor,
        delta: Tensor,
        valid: Tensor,
        tail: Tensor,
    ) -> tuple[Tensor, Tensor]:
        state = torch.zeros_like(sequence[:, 0])
        speed = torch.ones_like(state)
        proposals = self.content(sequence).tanh()
        gates = self.retain(sequence).sigmoid()
        speeds = F.softplus(self.speed(sequence))
        emitted = []
        for i in range(sequence.shape[1]):
            before = self.transition(state, speed, delta[:, i])
            moved = before + gates[:, i] * (proposals[:, i] - before)
            present = valid[:, i, None]
            state = torch.where(present, moved, state)
            speed = torch.where(present, speeds[:, i], speed)
            emitted.append(state)
        history = self.norm(sequence + self.read(torch.stack(emitted, dim=1)))
        terminal = self.transition(state, speed, tail)
        return history, self.norm(terminal + self.read(terminal))


class SurveillanceModel(nn.Module):
    def __init__(self, options: Architecture, grid: TimeGrid) -> None:
        super().__init__()
        self.options = options
        self.channels = FourChannels(options)
        self.layers = nn.ModuleList(
            ContinuousUpdate(options.width) for _ in range(options.depth)
        )
        self.head = HazardHead(options.width, grid, options.competing)

    def summary(self, batch: Batch) -> Tensor:
        sequence = self.channels(batch)
        gap = batch.gaps[:, :, 0]
        tail = batch.since_visit
        if not self.options.gap_step:
            gap = torch.ones_like(gap) * 12
            tail = torch.zeros_like(tail)
        state: Tensor = sequence[:, 0]
        for layer in self.layers:
            sequence, state = layer(sequence, gap, batch.valid, tail)
        return state

    def forward(self, batch: Batch) -> Tensor:
        rates: Tensor = self.head(self.summary(batch))
        return rates
