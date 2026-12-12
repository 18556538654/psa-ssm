from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from omegaconf import OmegaConf

from .risk import TimeGrid
from .selective import Architecture


@dataclass
class Protocol:
    labelled: float = 0.15
    imputations: int = 20
    bootstrap: int = 1000
    landmark_months: float = 12.0
    horizons: list[float] = field(default_factory=lambda: [12.0, 24.0, 60.0])
    nominal: float = 0.90
    action_threshold: float = 0.20
    specificity: float = 0.90


@dataclass
class Engineering:
    seed: int = 314
    width: int = 32
    depth: int = 2
    rate_ends: list[float] = field(default_factory=lambda: [12, 24, 36, 48, 60])
    learning_rate: float = 0.002
    weight_decay: float = 0.001
    clip_norm: float = 2.0
    batch_size: int = 32
    pretrain_epochs: int = 2
    fit_epochs: int = 3
    calibration_fraction: float = 0.20
    schedule_diagnostic: bool = False
    interval_events: bool = False
    later_accrual: bool = False
    threads: int = 1
    device: str = "cpu"
    model: str = "selective"
    ablation: str = "full"


@dataclass
class Settings:
    protocol: Protocol = field(default_factory=Protocol)
    engineering: Engineering = field(default_factory=Engineering)

    def validate(self) -> None:
        p, e = self.protocol, self.engineering
        if (
            p.imputations < 1
            or p.bootstrap < 2
            or not 0 < p.labelled <= 1
            or p.landmark_months <= 0
        ):
            raise ValueError("invalid study design")
        if not all(
            0 < v < 1
            for v in (
                p.nominal,
                p.action_threshold,
                p.specificity,
                e.calibration_fraction,
            )
        ):
            raise ValueError("invalid protocol probability")
        if (
            not p.horizons
            or 24 not in p.horizons
            or len(set(p.horizons)) != len(p.horizons)
        ):
            raise ValueError("primary horizon required and horizons must be unique")
        grid = TimeGrid(tuple(e.rate_ends))
        if any(h <= 0 or h > grid.ends[-1] for h in p.horizons):
            raise ValueError("evaluation horizon exceeds model grid")
        if min(e.width, e.depth, e.batch_size, e.fit_epochs, e.threads) < 1:
            raise ValueError("positive training dimensions required")
        if e.pretrain_epochs < 0 or e.seed < 0:
            raise ValueError("invalid pretraining plan")
        if e.learning_rate <= 0 or e.clip_norm <= 0 or e.weight_decay < 0:
            raise ValueError("invalid optimizer configuration")
        if e.model not in {"selective", "grud", "lstm", "transformer", "gated_linear"}:
            raise ValueError("unknown encoder")
        if e.ablation not in {
            "full",
            "blind",
            "no_mask",
            "no_actions",
            "constant_step",
            "no_imaging",
            "no_kinetics",
            "single_cause",
            "no_pretraining",
        }:
            raise ValueError("unknown component contrast")
        if e.model != "selective" and e.ablation != "full":
            raise ValueError("channel contrasts are defined for the selective encoder")

    def architecture(self) -> Architecture:
        e = self.engineering
        return Architecture(
            width=e.width,
            depth=e.depth,
            use_actions=e.ablation not in ("blind", "no_actions"),
            use_masks=e.ablation not in ("blind", "no_mask"),
            gap_step=e.ablation != "constant_step",
            imaging=e.ablation != "no_imaging",
            kinetics=e.ablation != "no_kinetics",
            competing=e.ablation != "single_cause",
        )


def profile(path: Path, overrides: Sequence[str] = ()) -> Settings:
    document = OmegaConf.merge(
        OmegaConf.structured(Settings),
        OmegaConf.load(path),
        OmegaConf.from_dotlist(list(overrides)),
    )
    config = OmegaConf.to_object(document)
    if not isinstance(config, Settings):
        raise TypeError("profile must resolve to study settings")
    config.validate()
    return config
