from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from .interval_outcomes import interval_loss
from .risk import TimeGrid, first_crossing, incidence, negative_log_likelihood
from .selective import SurveillanceModel
from .sequences import Kind, SequenceComparator
from .settings import Settings
from .trajectory import Landmark, Matrix, Standardization, pack


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


@contextmanager
def atomic_target(target: Path) -> Iterator[Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, raw = tempfile.mkstemp(dir=target.parent, prefix=".stage-")
    os.close(handle)
    tmp = Path(raw)
    try:
        yield tmp
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(target: Path, document: object) -> None:
    with atomic_target(target) as tmp:
        tmp.write_text(
            json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def make_model(config: Settings) -> SurveillanceModel | SequenceComparator:
    grid = TimeGrid(tuple(config.engineering.rate_ends))
    architecture = config.architecture()
    kind = config.engineering.model
    if kind == "selective":
        return SurveillanceModel(architecture, grid)
    return SequenceComparator(cast(Kind, kind), architecture, grid)


@dataclass(frozen=True)
class Parallel:
    rank: int
    size: int
    device: str

    @classmethod
    def connect(cls, device: str) -> Parallel:
        size = int(os.environ.get("WORLD_SIZE", 1))
        rank = int(os.environ.get("RANK", 0))
        if size > 1:
            if device.startswith("cuda"):
                local = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local)
                device = f"cuda:{local}"
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(
                    "nccl" if device.startswith("cuda") else "gloo"
                )
            rank, size = (
                torch.distributed.get_rank(),
                torch.distributed.get_world_size(),
            )
        return cls(rank, size, device)

    def wrap(self, module: nn.Module) -> nn.Module:
        module.to(self.device)
        if self.size == 1:
            return module
        ids = (
            [torch.device(self.device).index or 0]
            if self.device.startswith("cuda")
            else None
        )
        return DistributedDataParallel(
            module, device_ids=ids, find_unused_parameters=True
        )

    def barrier(self) -> None:
        if self.size > 1:
            torch.distributed.barrier()


def training_fingerprint(
    rows: Sequence[Landmark], scales: Standardization, config: Settings
) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(asdict(config), sort_keys=True).encode())
    for arr in (scales.center, scales.scale):
        digest.update(arr.tobytes())
    seen: set[int] = set()
    for row in rows:
        digest.update(
            repr((row.key, row.month, row.remaining, row.cause, row.static)).encode()
        )
        if row.key not in seen:
            for key in ("values", "available", "actions", "intervals", "months"):
                digest.update(getattr(row.history, key).tobytes())
            seen.add(row.key)
    return digest.hexdigest()


@dataclass(frozen=True)
class Step:
    epoch: int
    batch: int
    loss: float
    gradient_norm: float


@dataclass
class Cursor:
    epoch: int = 0
    batch: int = 0
    steps: int = 0


class StudyFit:
    def __init__(
        self, config: Settings, scale: Standardization, parallel: Parallel, seed: int
    ) -> None:
        self.config = config
        self.scale = scale
        self.parallel = parallel
        self.seed = seed
        self.grid = TimeGrid(tuple(config.engineering.rate_ends))
        set_seed(seed)
        self.raw = make_model(config)
        self.model = parallel.wrap(self.raw)
        self.optimizer = self.new_optimizer()
        self.cursor = Cursor()

    def new_optimizer(self) -> torch.optim.AdamW:
        e = self.config.engineering
        return torch.optim.AdamW(
            self.model.parameters(), lr=e.learning_rate, weight_decay=e.weight_decay
        )

    def new_phase(self) -> None:
        self.cursor = Cursor()
        self.optimizer = self.new_optimizer()

    def indices(self, n: int, epoch: int) -> list[list[int]]:
        if n < 1:
            raise ValueError("no training landmarks")
        batch = self.config.engineering.batch_size
        parallel = self.parallel
        ordering = np.random.default_rng([self.seed, epoch]).permutation(n)
        extra = (-len(ordering)) % parallel.size
        if extra:
            ordering = np.r_[ordering, np.resize(ordering, extra)]
        local = ordering[parallel.rank :: parallel.size]
        return [local[k : k + batch].tolist() for k in range(0, len(local), batch)]

    def update(self, rows: Sequence[Landmark]) -> Step:
        self.model.train()
        batch = pack(rows, self.scale).to(self.parallel.device)
        self.optimizer.zero_grad(set_to_none=True)
        output: Tensor = self.model(batch)
        loss = (
            interval_loss(output, batch.remaining, batch.cause, batch.lower, self.grid)
            if self.config.engineering.interval_events
            else negative_log_likelihood(
                output, batch.remaining, batch.cause, self.grid
            )
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite training likelihood")
        torch.autograd.backward(loss)
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.engineering.clip_norm,
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        return Step(
            self.cursor.epoch, self.cursor.batch, loss.detach().item(), norm.item()
        )

    def train(
        self, rows: Sequence[Landmark], epochs: int, limit: int | None = None
    ) -> list[Step]:
        if limit is not None and limit < 1:
            raise ValueError("step limit must be positive")
        results = []
        while self.cursor.epoch < epochs:
            batches = self.indices(len(rows), self.cursor.epoch)
            index = batches[self.cursor.batch]
            results.append(self.update([rows[k] for k in index]))
            self.cursor.batch += 1
            self.cursor.steps += 1
            if self.cursor.batch == len(batches):
                self.cursor.epoch += 1
                self.cursor.batch = 0
            if limit is not None and len(results) == limit:
                break
        return results

    def save(self, path: Path, fingerprint: str) -> None:
        if self.parallel.rank == 0:
            np_rng = np.random.get_state(legacy=True)
            if not isinstance(np_rng, tuple):
                raise ValueError(
                    "optimizer snapshots require the seeded legacy NumPy generator"
                )
            state = {
                "schema": 1,
                "seed": self.seed,
                "cursor": asdict(self.cursor),
                "fingerprint": fingerprint,
                "parameters": self.raw.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "center": torch.from_numpy(self.scale.center),
                "scale": torch.from_numpy(self.scale.scale),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": (
                    np_rng[0],
                    torch.from_numpy(np_rng[1].astype(np.int64)),
                    *np_rng[2:],
                ),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all()
                    if self.parallel.device.startswith("cuda")
                    else []
                ),
                "world_size": self.parallel.size,
            }
            with atomic_target(path) as tmp:
                with tmp.open("wb") as stream:
                    torch.save(state, stream)
        self.parallel.barrier()

    def restore(self, path: Path, fingerprint: str) -> None:
        state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["fingerprint"] != fingerprint
            or state["schema"] != 1
            or state["world_size"] != self.parallel.size
        ):
            raise ValueError("training data, profile or parallel topology changed")
        if not np.array_equal(
            state["center"].numpy(), self.scale.center
        ) or not np.array_equal(state["scale"].numpy(), self.scale.scale):
            raise ValueError("normalization changed")
        self.raw.load_state_dict(state["parameters"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.cursor = Cursor(**state["cursor"])
        self.seed = state["seed"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        rng = state["numpy_rng"]
        np.random.set_state((rng[0], rng[1].numpy().astype(np.uint32), *rng[2:]))
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def risks(self, rows: Sequence[Landmark], horizons: Sequence[float]) -> Matrix:
        return self.readouts(rows, horizons)[0]

    def readouts(
        self, rows: Sequence[Landmark], horizons: Sequence[float]
    ) -> tuple[Matrix, Matrix]:
        if not rows:
            raise ValueError("empty retrospective assessment")
        self.model.eval()
        values = []
        crossings = []
        size = self.config.engineering.batch_size
        with torch.no_grad():
            for start in range(0, len(rows), size):
                batch = pack(rows[start : start + size], self.scale).to(
                    self.parallel.device
                )
                rates: Tensor = self.raw(batch)
                crossings.append(
                    first_crossing(
                        rates, self.grid, self.config.protocol.action_threshold
                    )
                    .cpu()
                    .numpy()
                )
                values.append(
                    incidence(rates, self.grid, horizons)[:, :, 0].cpu().numpy()
                )
        return np.concatenate(values).astype(float), np.concatenate(crossings).astype(
            float
        )


def phase(
    trainer: StudyFit,
    rows: Sequence[Landmark],
    epochs: int,
    path: Path,
    *,
    parent_data: str | None = None,
) -> dict[str, int | float | None]:
    fingerprint = training_fingerprint(rows, trainer.scale, trainer.config)
    if parent_data is not None:
        fingerprint = hashlib.sha256((fingerprint + parent_data).encode()).hexdigest()
    if path.is_file():
        trainer.restore(path, fingerprint)
    initial = trainer.cursor.steps
    losses: list[float] = []
    while trainer.cursor.epoch < epochs:
        steps = trainer.train(rows, trainer.cursor.epoch + 1)
        losses.extend(s.loss for s in steps)
        trainer.save(path, fingerprint)
    return {
        "epochs": trainer.cursor.epoch,
        "total_updates": trainer.cursor.steps,
        "updates_this_run": trainer.cursor.steps - initial,
        "mean_batch_loss_this_run": math.fsum(losses) / len(losses) if losses else None,
    }
