"""Validated configuration for the first OpenMM protein-only workflow."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass(frozen=True)
class OpenMMConfig:
    """Explicit-solvent, CPU-only NVT settings.

    Defaults are intended for a short pipeline smoke run, not production
    sampling. Input must be a complete, standard-protein PDB.
    """

    forcefield_files: Tuple[str, ...] = (
        "amber14-all.xml",
        "amber14/tip3p.xml",
    )
    water_model: str = "tip3p"
    ph: float = 7.0
    padding_nm: float = 1.0
    ionic_strength_molar: float = 0.15
    nonbonded_cutoff_nm: float = 1.0
    temperature_K: float = 300.0
    friction_per_ps: float = 1.0
    timestep_ps: float = 0.002
    minimization_max_iterations: int = 1000
    minimization_tolerance_kj_mol_nm: float = 10.0
    steps: int = 100
    report_interval: int = 10
    cpu_threads: int = 2
    random_seed: int = 20261217

    def __post_init__(self) -> None:
        if not self.forcefield_files or not all(
            isinstance(x, str) and x.strip() for x in self.forcefield_files
        ):
            raise ValueError("forcefield_files must contain non-empty XML names")
        if self.water_model not in {"tip3p"}:
            raise ValueError("v0.1 currently supports only the TIP3P water model")
        if not 0.0 <= self.ph <= 14.0:
            raise ValueError("ph must be between 0 and 14")
        if self.padding_nm < 0.5:
            raise ValueError("padding_nm must be >= 0.5 nm")
        if self.ionic_strength_molar < 0.0:
            raise ValueError("ionic_strength_molar cannot be negative")
        if self.nonbonded_cutoff_nm <= 0:
            raise ValueError("nonbonded_cutoff_nm must be positive")
        if self.temperature_K <= 0:
            raise ValueError("temperature_K must be positive")
        if self.friction_per_ps <= 0:
            raise ValueError("friction_per_ps must be positive")
        if not 0 < self.timestep_ps <= 0.002:
            raise ValueError("v0.1 supports timesteps in (0, 0.002] ps only")
        if self.minimization_max_iterations < 0:
            raise ValueError("minimization_max_iterations cannot be negative")
        if self.minimization_tolerance_kj_mol_nm <= 0:
            raise ValueError("minimization tolerance must be positive")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if not 1 <= self.report_interval <= self.steps:
            raise ValueError("report_interval must be between 1 and steps")
        if self.cpu_threads < 1:
            raise ValueError("cpu_threads must be >= 1")
        if not 1 <= self.random_seed <= 2**31 - 1:
            raise ValueError("random_seed must be in [1, 2^31-1]")

    def to_dict(self) -> dict:
        return asdict(self)
