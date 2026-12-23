"""Coordinate-unit helpers for MolArch's canonical Angstrom convention."""
from __future__ import annotations

import numpy as np

_UNIT_TO_ANGSTROM = {
    "a": 1.0,
    "å": 1.0,
    "angstrom": 1.0,
    "angstroms": 1.0,
    "nm": 10.0,
    "nanometer": 10.0,
    "nanometers": 10.0,
}


def normalize_length_unit(unit: str) -> str:
    """Return the canonical unit name for supported length units."""
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Coordinate unit must be a non-empty string")
    key = unit.strip().lower()
    if key not in _UNIT_TO_ANGSTROM:
        raise ValueError(
            f"Unsupported coordinate unit {unit!r}; supported units are Angstrom and nm"
        )
    return "angstrom" if _UNIT_TO_ANGSTROM[key] == 1.0 else "nm"


def convert_length(values, *, from_unit: str, to_unit: str = "angstrom") -> np.ndarray:
    """Convert coordinates or distances between Angstrom and nanometer."""
    src = normalize_length_unit(from_unit)
    dst = normalize_length_unit(to_unit)
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Length values must contain only finite numbers")
    src_factor = _UNIT_TO_ANGSTROM[src]
    dst_factor = _UNIT_TO_ANGSTROM[dst]
    return np.array(array * (src_factor / dst_factor), dtype=np.float64, copy=True)
