"""Format-neutral trajectory data models and reader protocol."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol, runtime_checkable
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class TrajectoryMetadata:
    """Provenance and dimensions for a trajectory/topology pair.

    MolArch's canonical trajectory units are Angstrom for coordinates and
    picoseconds for time. Atom row order is the order in the supplied topology.
    """

    backend: str
    backend_version: str
    topology_file: str
    trajectory_file: str
    trajectory_format: str
    atom_count: int
    frame_count: int
    frame_interval_ps: float | None
    coordinate_unit: str = "angstrom"
    time_unit: str = "ps"

    def __post_init__(self) -> None:
        for field_name in (
            "backend", "backend_version", "topology_file", "trajectory_file",
            "trajectory_format",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if isinstance(self.atom_count, bool) or not isinstance(self.atom_count, int) or self.atom_count <= 0:
            raise ValueError("atom_count must be a positive integer")
        if isinstance(self.frame_count, bool) or not isinstance(self.frame_count, int) or self.frame_count <= 0:
            raise ValueError("frame_count must be a positive integer")
        if self.coordinate_unit != "angstrom" or self.time_unit != "ps":
            raise ValueError("MolArch trajectory units must be Angstrom and ps")
        if self.frame_interval_ps is not None:
            interval = float(self.frame_interval_ps)
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError("frame_interval_ps must be finite and positive")
            object.__setattr__(self, "frame_interval_ps", interval)


@dataclass(frozen=True, slots=True)
class TrajectoryFrame:
    """One immutable frame; row i maps to atom i in the topology."""

    frame_index: int
    time_ps: float
    positions_angstrom: np.ndarray
    box_dimensions: tuple[float, float, float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.frame_index, bool) or not isinstance(self.frame_index, int) or self.frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        time_ps = float(self.time_ps)
        if not math.isfinite(time_ps):
            raise ValueError("time_ps must be finite")
        positions = np.array(self.positions_angstrom, dtype=np.float64, copy=True)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
            raise ValueError("positions_angstrom must have shape (n_atoms, 3), n_atoms > 0")
        if not np.isfinite(positions).all():
            raise ValueError("positions_angstrom must contain only finite values")
        positions.setflags(write=False)
        object.__setattr__(self, "time_ps", time_ps)
        object.__setattr__(self, "positions_angstrom", positions)

        box = self.box_dimensions
        if box is not None:
            values = tuple(float(value) for value in box)
            if len(values) != 6 or not all(math.isfinite(value) for value in values):
                raise ValueError("box_dimensions must contain six finite values")
            if any(value <= 0 for value in values[:3]):
                raise ValueError("Periodic box lengths must be positive")
            if any(value <= 0 or value >= 180 for value in values[3:]):
                raise ValueError("Periodic box angles must be between 0 and 180 degrees")
            object.__setattr__(self, "box_dimensions", values)

    @property
    def atom_count(self) -> int:
        return int(self.positions_angstrom.shape[0])


@runtime_checkable
class TrajectoryReader(Protocol):
    """Minimal streaming interface implemented by trajectory backends."""

    @property
    def metadata(self) -> TrajectoryMetadata: ...

    def iter_frames(
        self, *, start: int = 0, stop: int | None = None, step: int = 1
    ) -> Iterator[TrajectoryFrame]: ...

    def close(self) -> None: ...
