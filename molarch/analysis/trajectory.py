"""Streaming structural analysis for molecular trajectories.

Coordinate convention: Angstrom. Time convention: ps. Atom indices are
zero-based and must follow the topology order used by the trajectory reader.

Important: input trajectories must already be made whole/imaged consistently
across periodic boundaries before RMSD/RMSF analysis. This module does not
perform PBC unwrapping, molecule reconstruction, or atom correspondence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import math

import numpy as np

from molarch.trajectories.base import TrajectoryReader


def _coordinates(value, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
        raise ValueError(f"{name} must have shape (n_atoms, 3), n_atoms > 0")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return array


def _indices(value: Sequence[int] | None, *, atom_count: int, name: str,
             default_all: bool = False) -> tuple[int, ...]:
    if value is None:
        if default_all:
            return tuple(range(atom_count))
        raise ValueError(f"{name} must be provided")
    result = tuple(value)
    if not result:
        raise ValueError(f"{name} must contain at least one atom index")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in result):
        raise TypeError(f"{name} must contain integer atom indices")
    result = tuple(int(i) for i in result)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate atom indices")
    if any(i < 0 or i >= atom_count for i in result):
        raise IndexError(f"{name} contains an atom index outside 0..{atom_count - 1}")
    return result


def align_positions(mobile, reference, *, fit_indices: Sequence[int]) -> np.ndarray:
    """Rigidly align ``mobile`` onto ``reference`` using unweighted Kabsch.

    Returns a new array; neither input is modified. At least three non-collinear
    fit atoms are required to define a stable 3-D rotation.
    """
    mob = _coordinates(mobile, name="mobile")
    ref = _coordinates(reference, name="reference")
    if mob.shape != ref.shape:
        raise ValueError("mobile and reference must have identical (n_atoms, 3) shape")
    fit = _indices(fit_indices, atom_count=mob.shape[0], name="fit_indices")
    if len(fit) < 3:
        raise ValueError("At least three fit atoms are required for 3-D alignment")

    p = mob[np.asarray(fit, dtype=np.int64)]
    q = ref[np.asarray(fit, dtype=np.int64)]
    p_center = p.mean(axis=0)
    q_center = q.mean(axis=0)
    p0 = p - p_center
    q0 = q - q_center
    if np.linalg.matrix_rank(p0, tol=1e-10) < 2:
        raise ValueError("mobile fit atoms are collinear or coincident")
    if np.linalg.matrix_rank(q0, tol=1e-10) < 2:
        raise ValueError("reference fit atoms are collinear or coincident")

    covariance = p0.T @ q0
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3, dtype=np.float64)
    correction[2, 2] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    rotation = u @ correction @ vt
    aligned = (mob - p_center) @ rotation + q_center
    if not np.isfinite(aligned).all():
        raise ValueError("alignment produced non-finite coordinates")
    return aligned


def _readonly(values, dtype=None) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class TrajectoryAnalysisResult:
    """Frame-wise metrics plus per-atom RMSF, with explicit unit metadata."""

    frame_indices: np.ndarray
    times_ps: np.ndarray
    rmsd_angstrom: np.ndarray | None
    rmsf_angstrom: np.ndarray | None
    rmsf_atom_indices: tuple[int, ...]
    radius_of_gyration_angstrom: np.ndarray | None
    fit_atom_indices: tuple[int, ...]
    measure_atom_indices: tuple[int, ...]
    backend: str
    topology_file: str
    trajectory_file: str

    def __post_init__(self) -> None:
        frame_indices = _readonly(self.frame_indices, dtype=np.int64)
        times = _readonly(self.times_ps, dtype=np.float64)
        if frame_indices.ndim != 1 or times.ndim != 1 or len(frame_indices) != len(times):
            raise ValueError("frame_indices and times_ps must be equal-length 1-D arrays")
        if len(frame_indices) == 0:
            raise ValueError("Analysis result must contain at least one frame")
        if not np.isfinite(times).all():
            raise ValueError("times_ps contains non-finite values")
        if len(frame_indices) > 1 and np.any(np.diff(frame_indices) <= 0):
            raise ValueError("frame_indices must be strictly increasing")
        if len(times) > 1 and np.any(np.diff(times) < 0):
            raise ValueError("times_ps must be non-decreasing")
        object.__setattr__(self, "frame_indices", frame_indices)
        object.__setattr__(self, "times_ps", times)

        for field_name in ("rmsd_angstrom", "radius_of_gyration_angstrom"):
            value = getattr(self, field_name)
            if value is not None:
                array = _readonly(value, dtype=np.float64)
                if array.shape != times.shape or not np.isfinite(array).all():
                    raise ValueError(f"{field_name} must be finite and match the frame count")
                if np.any(array < 0):
                    raise ValueError(f"{field_name} cannot contain negative values")
                object.__setattr__(self, field_name, array)

        if self.rmsf_angstrom is not None:
            array = _readonly(self.rmsf_angstrom, dtype=np.float64)
            if array.ndim != 1 or len(array) != len(self.rmsf_atom_indices):
                raise ValueError("rmsf_angstrom must have one value per rmsf_atom_indices entry")
            if not np.isfinite(array).all() or np.any(array < 0):
                raise ValueError("rmsf_angstrom must contain finite non-negative values")
            object.__setattr__(self, "rmsf_angstrom", array)

    @property
    def frame_count(self) -> int:
        return int(self.frame_indices.size)

    def to_dict(self) -> dict:
        """Return JSON-compatible output with explicit units and selections."""
        return {
            "schema_version": 1,
            "backend": self.backend,
            "topology_file": self.topology_file,
            "trajectory_file": self.trajectory_file,
            "coordinate_unit": "angstrom",
            "time_unit": "ps",
            "frame_count": self.frame_count,
            "frame_indices": self.frame_indices.tolist(),
            "times_ps": self.times_ps.tolist(),
            "rmsd_angstrom": None if self.rmsd_angstrom is None else self.rmsd_angstrom.tolist(),
            "rmsf_angstrom": None if self.rmsf_angstrom is None else self.rmsf_angstrom.tolist(),
            "rmsf_atom_indices": list(self.rmsf_atom_indices),
            "radius_of_gyration_angstrom": (
                None if self.radius_of_gyration_angstrom is None
                else self.radius_of_gyration_angstrom.tolist()
            ),
            "fit_atom_indices": list(self.fit_atom_indices),
            "measure_atom_indices": list(self.measure_atom_indices),
        }


def analyze_trajectory(
    reader: TrajectoryReader,
    reference_coordinates,
    *,
    fit_indices: Sequence[int],
    measure_indices: Sequence[int] | None = None,
    masses_da: Sequence[float] | None = None,
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
    calculate_rmsd: bool = True,
    calculate_rmsf: bool = True,
    calculate_radius_of_gyration: bool = False,
) -> TrajectoryAnalysisResult:
    """Calculate RMSD, RMSF and optionally mass-weighted radius of gyration.

    RMSD is computed after least-squares alignment on ``fit_indices`` and
    measured over ``measure_indices``. RMSF is calculated on the measured atoms
    after the same per-frame alignment, using population variance (N frames).
    Radius of gyration is calculated over all atoms and requires explicit
    positive masses in daltons.

    The caller is responsible for supplying reference coordinates with exactly
    the same atom order as the trajectory topology and for PBC unwrapping or
    imaging before this analysis. No chemical identity mapping is inferred.
    """
    if not (calculate_rmsd or calculate_rmsf or calculate_radius_of_gyration):
        raise ValueError("At least one trajectory metric must be enabled")

    reference = _coordinates(reference_coordinates, name="reference_coordinates")
    metadata = reader.metadata
    atom_count = int(metadata.atom_count)
    if reference.shape[0] != atom_count:
        raise ValueError(
            f"Reference atom count {reference.shape[0]} does not match trajectory topology {atom_count}"
        )

    fit = _indices(fit_indices, atom_count=atom_count, name="fit_indices")
    measure = _indices(measure_indices, atom_count=atom_count,
                       name="measure_indices", default_all=True)

    masses = None
    if calculate_radius_of_gyration:
        if masses_da is None:
            raise ValueError("masses_da is required for mass-weighted radius of gyration")
        masses = np.asarray(masses_da, dtype=np.float64)
        if masses.shape != (atom_count,) or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("masses_da must contain one finite positive mass per topology atom")

    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("start must be a non-negative integer")
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError("step must be a positive integer")
    if stop is not None and (
        isinstance(stop, bool) or not isinstance(stop, int) or stop < start
    ):
        raise ValueError("stop must be an integer greater than or equal to start")

    frame_indices: list[int] = []
    times: list[float] = []
    rmsd_values: list[float] = []
    rg_values: list[float] = []
    running_mean = None
    running_m2 = None
    frame_total = 0
    last_frame_index = -1

    for frame in reader.iter_frames(start=start, stop=stop, step=step):
        if frame.positions_angstrom.shape != (atom_count, 3):
            raise ValueError(
                f"Frame {frame.frame_index} atom shape {frame.positions_angstrom.shape} "
                f"does not match expected ({atom_count}, 3)"
            )
        if frame.frame_index <= last_frame_index:
            raise ValueError("Trajectory frame indices must be strictly increasing")
        last_frame_index = frame.frame_index
        positions = _coordinates(frame.positions_angstrom, name="frame positions")
        aligned = align_positions(positions, reference, fit_indices=fit)
        frame_indices.append(int(frame.frame_index))
        times.append(float(frame.time_ps))

        selected = aligned[np.asarray(measure, dtype=np.int64)]
        reference_selected = reference[np.asarray(measure, dtype=np.int64)]
        if calculate_rmsd:
            delta = selected - reference_selected
            rmsd_values.append(float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))))

        if calculate_rmsf:
            frame_total += 1
            if running_mean is None:
                running_mean = selected.copy()
                running_m2 = np.zeros_like(selected)
            else:
                delta = selected - running_mean
                running_mean += delta / frame_total
                delta2 = selected - running_mean
                running_m2 += delta * delta2

        if calculate_radius_of_gyration:
            assert masses is not None
            center = np.average(positions, axis=0, weights=masses)
            squared = np.sum((positions - center) ** 2, axis=1)
            rg_values.append(float(np.sqrt(np.sum(masses * squared) / np.sum(masses))))

    if not frame_indices:
        raise ValueError("Trajectory selection produced no frames")

    rmsf_values = None
    if calculate_rmsf:
        assert running_m2 is not None
        rmsf_values = np.sqrt(np.sum(running_m2, axis=1) / frame_total)

    return TrajectoryAnalysisResult(
        frame_indices=np.asarray(frame_indices, dtype=np.int64),
        times_ps=np.asarray(times, dtype=np.float64),
        rmsd_angstrom=np.asarray(rmsd_values, dtype=np.float64) if calculate_rmsd else None,
        rmsf_angstrom=rmsf_values,
        rmsf_atom_indices=measure if calculate_rmsf else (),
        radius_of_gyration_angstrom=(
            np.asarray(rg_values, dtype=np.float64) if calculate_radius_of_gyration else None
        ),
        fit_atom_indices=fit,
        measure_atom_indices=measure,
        backend=str(metadata.backend),
        topology_file=str(metadata.topology_file),
        trajectory_file=str(metadata.trajectory_file),
    )


__all__ = ["TrajectoryAnalysisResult", "align_positions", "analyze_trajectory"]
