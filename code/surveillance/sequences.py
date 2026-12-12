from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .records import Order
from .risk import HazardHead, TimeGrid
from .selective import Architecture, FourChannels
from .trajectory import VALUES, Batch


class DecayRecurrent(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        features = len(VALUES)
        self.shrink_value = nn.Parameter(torch.zeros(features))
        self.offset_value = nn.Parameter(torch.zeros(features))
        self.shrink_state = nn.Linear(features, width)
        self.cell = nn.GRUCell(features * 2 + len(Order) + 3, width)
        self.width = width

    def forward(self, batch: Batch) -> Tensor:
        state = batch.values.new_zeros((len(batch.values), self.width))
        age = torch.zeros_like(batch.values[:, 0])
        for k in range(batch.values.size(1)):
            age = age + batch.gaps[:, k, :1]
            mask = batch.measured[:, k]
            gamma = torch.exp(
                -F.relu(age * F.softplus(self.shrink_value) + self.offset_value)
            )
            past = batch.values[:, k] * (mask + (1 - mask) * gamma)
            hidden = state * torch.exp(-F.relu(self.shrink_state(age)))
            inputs = torch.cat((past, mask, batch.actions[:, k], batch.static), -1)
            updated = self.cell(inputs, hidden)
            state = torch.where(batch.valid[:, k, None], updated, state)
            age = age * (1 - mask)
        return state


class RecurrentAttention(nn.Module):
    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(width, width, depth, batch_first=True)
        self.score = nn.Sequential(
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1)
        )

    def forward(self, sequence: Tensor, valid: Tensor) -> Tensor:
        out, _ = self.lstm(sequence)
        logits = self.score(out).squeeze(-1).masked_fill(~valid, -torch.inf)
        return torch.sum(logits.softmax(1).unsqueeze(-1) * out, 1)


class VisitTransformer(nn.Module):
    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        if width % 4:
            raise ValueError("four attention heads require width divisible by four")
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)

    def forward(self, sequence: Tensor, valid: Tensor) -> Tensor:
        width = sequence.shape[-1]
        pos = torch.arange(
            sequence.shape[1], device=sequence.device, dtype=sequence.dtype
        )
        freq = torch.exp(
            torch.arange(0, width, 2, device=sequence.device, dtype=sequence.dtype)
            * (-9.210340371976184 / width)
        )
        angles = pos[:, None] * freq
        phase = torch.stack([angles.sin(), angles.cos()], -1).flatten(1)
        transformed: Tensor = self.encoder(
            sequence + phase, src_key_padding_mask=~valid
        )
        return transformed[
            torch.arange(len(valid), device=valid.device), valid.sum(1) - 1
        ]


class LinearAttentionCell(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.forget = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, sequence: Tensor, valid: Tensor) -> Tensor:
        q = self.query(sequence)
        k = self.key(sequence)
        v = self.value(sequence)
        gates = self.forget(sequence).sigmoid()
        width = sequence.shape[-1]
        memory = sequence.new_zeros((len(sequence), width, width))
        reads = []
        for t in range(sequence.shape[1]):
            outer = k[:, t, :, None] * v[:, t, None, :]
            update = gates[:, t, :, None] * memory + outer
            memory = torch.where(valid[:, t, None, None], update, memory)
            read = (q[:, t, :, None] * memory).sum(1) / width**0.5
            reads.append(read)
        mixed: Tensor = self.norm(sequence + self.output(torch.stack(reads, dim=1)))
        return mixed


Kind = Literal["lstm", "transformer", "gated_linear", "grud"]


class SequenceComparator(nn.Module):
    def __init__(self, kind: Kind, options: Architecture, grid: TimeGrid) -> None:
        super().__init__()
        self.kind = kind
        self.channels: FourChannels | None = None
        self.core: nn.Module
        if kind == "grud":
            self.core = DecayRecurrent(options.width)
        else:
            self.channels = FourChannels(options)
            if kind == "lstm":
                self.core = RecurrentAttention(options.width, options.depth)
            elif kind == "transformer":
                self.core = VisitTransformer(options.width, options.depth)
            elif kind == "gated_linear":
                self.core = nn.ModuleList(
                    LinearAttentionCell(options.width) for _ in range(options.depth)
                )
            else:
                raise ValueError("unknown sequence comparator")
        self.head = HazardHead(options.width, grid, options.competing)

    def summary(self, batch: Batch) -> Tensor:
        if self.channels is None:
            decayed: Tensor = self.core(batch)
            return decayed
        sequence: Tensor = self.channels(batch)
        if isinstance(self.core, nn.ModuleList):
            for cell in self.core:
                sequence = cell(sequence, batch.valid)
            last = batch.valid.sum(1) - 1
            return sequence[torch.arange(len(last), device=last.device), last]
        pooled: Tensor = self.core(sequence, batch.valid)
        return pooled

    def forward(self, batch: Batch) -> Tensor:
        rates: Tensor = self.head(self.summary(batch))
        return rates
