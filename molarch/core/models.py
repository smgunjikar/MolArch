"""Validated, format-neutral molecular system data models.

All coordinates stored by :class:`MolecularSystem` are canonical Angstroms.
The module deliberately does not infer bonds, protonation states, atom types,
force-field parameters, or chemical validity from coordinates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import json
import math
import re

import numpy as np

from .units import convert_length, normalize_length_unit

_SCHEMA_VERSION = 1
_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")


def _nonempty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_finite(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite when provided")
    return result


def _json_metadata(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise TypeError("metadata must be a mapping")
    copied = deepcopy(dict(value))
    try:
        # Enforce portability: metadata must be JSON serializable.
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata must contain JSON-compatible finite values: {exc}") from exc
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class Atom:
    """One atom in a molecular topology; ``index`` is zero-based and contiguous."""

    index: int
    name: str
    element: str
    residue_name: str
    residue_number: int | str
    chain_id: str = ""
    insertion_code: str = ""
    altloc: str = ""
    serial: int | None = None
    source_index: int | None = None
    formal_charge: int | None = None
    mass_da: float | None = None
    atom_type: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("Atom index must be a non-negative integer")
        object.__setattr__(self, "name", _nonempty(self.name, "Atom name"))
        raw_element = _nonempty(self.element, "Element")
        element = raw_element[0].upper() + raw_element[1:].lower()
        if not _ELEMENT_RE.match(element):
            raise ValueError(f"Invalid element symbol: {self.element!r}")
        object.__setattr__(self, "element", element)
        object.__setattr__(self, "residue_name", _nonempty(self.residue_name, "Residue name"))
        if isinstance(self.residue_number, bool) or not isinstance(self.residue_number, (int, str)):
            raise TypeError("residue_number must be an integer or string")
        if isinstance(self.residue_number, str) and not self.residue_number.strip():
            raise ValueError("residue_number cannot be an empty string")
        for field_name in ("chain_id", "insertion_code", "altloc"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
            object.__setattr__(self, field_name, value.strip())
        for field_name in ("serial", "source_index"):
            value = getattr(self, field_name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{field_name} must be an integer or None")
        if self.formal_charge is not None and (
            isinstance(self.formal_charge, bool) or not isinstance(self.formal_charge, int)
        ):
            raise TypeError("formal_charge must be an integer or None")
        object.__setattr__(self, "mass_da", _optional_finite(self.mass_da, "mass_da"))
        if self.mass_da is not None and self.mass_da <= 0:
            raise ValueError("mass_da must be positive")
        if self.atom_type is not None:
            object.__setattr__(self, "atom_type", _nonempty(self.atom_type, "atom_type"))

    @property
    def residue_key(self) -> tuple[str, int | str, str, str]:
        return (self.chain_id, self.residue_number, self.insertion_code, self.residue_name)

    @property
    def identity_key(self) -> tuple[str, int | str, str, str, str, str]:
        return (*self.residue_key, self.name, self.altloc)


@dataclass(frozen=True, slots=True)
class Bond:
    """A topology bond between two zero-based atom indices."""

    atom_i: int
    atom_j: int
    order: float = 1.0
    kind: str | None = None

    def __post_init__(self) -> None:
        for name in ("atom_i", "atom_j"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.atom_i == self.atom_j:
            raise ValueError("A bond cannot connect an atom to itself")
        order = float(self.order)
        if not math.isfinite(order) or order <= 0:
            raise ValueError("Bond order must be finite and positive")
        object.__setattr__(self, "order", order)
        if self.kind is not None:
            object.__setattr__(self, "kind", _nonempty(self.kind, "bond kind"))

    @property
    def canonical_pair(self) -> tuple[int, int]:
        return tuple(sorted((self.atom_i, self.atom_j)))


@dataclass(frozen=True, slots=True)
class MolecularTopology:
    """Immutable atom/bond topology with canonical contiguous atom indices."""

    atoms: tuple[Atom, ...]
    bonds: tuple[Bond, ...] = ()

    def __post_init__(self) -> None:
        atoms = tuple(self.atoms)
        bonds = tuple(self.bonds)
        if not atoms:
            raise ValueError("A molecular topology must contain at least one atom")
        if not all(isinstance(atom, Atom) for atom in atoms):
            raise TypeError("atoms must contain only Atom instances")
        if not all(isinstance(bond, Bond) for bond in bonds):
            raise TypeError("bonds must contain only Bond instances")
        expected = list(range(len(atoms)))
        observed = [atom.index for atom in atoms]
        if observed != expected:
            raise ValueError("Atom indices must be contiguous and match tuple order: 0..N-1")
        identities = [atom.identity_key for atom in atoms]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate atom identity keys found in topology")
        seen_bonds: set[tuple[int, int]] = set()
        for bond in bonds:
            if bond.atom_i >= len(atoms) or bond.atom_j >= len(atoms):
                raise ValueError(f"Bond {bond.canonical_pair} references an atom outside the topology")
            pair = bond.canonical_pair
            if pair in seen_bonds:
                raise ValueError(f"Duplicate bond found for atom pair {pair}")
            seen_bonds.add(pair)
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "bonds", bonds)

    @property
    def atom_count(self) -> int:
        return len(self.atoms)

    @property
    def bond_count(self) -> int:
        return len(self.bonds)


@dataclass(frozen=True, slots=True)
class MolecularSystem:
    """A single molecular configuration with topology and Angstrom coordinates.

    This is a data container, not a structure-preparation or simulation engine.
    It does not infer missing chemistry or force-field parameters.
    """

    name: str
    topology: MolecularTopology
    coordinates: np.ndarray = field(repr=False, compare=False)
    metadata: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    coordinate_unit: str = "angstrom"

    def __post_init__(self) -> None:
        name = _nonempty(self.name, "System name")
        if not isinstance(self.topology, MolecularTopology):
            raise TypeError("topology must be a MolecularTopology")
        unit = normalize_length_unit(self.coordinate_unit)
        coordinates = convert_length(self.coordinates, from_unit=unit, to_unit="angstrom")
        if coordinates.ndim != 2 or coordinates.shape != (self.topology.atom_count, 3):
            raise ValueError(
                "coordinates must have shape (number_of_atoms, 3); "
                f"expected ({self.topology.atom_count}, 3), got {coordinates.shape}"
            )
        coordinates.setflags(write=False)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "metadata", _json_metadata(self.metadata))
        object.__setattr__(self, "coordinate_unit", "angstrom")

    @property
    def atom_count(self) -> int:
        return self.topology.atom_count

    @property
    def bond_count(self) -> int:
        return self.topology.bond_count

    @property
    def coordinates_angstrom(self) -> np.ndarray:
        """Read-only Cartesian coordinates in Angstroms, shape ``(N, 3)``."""
        return self.coordinates

    def with_coordinates(self, coordinates, *, unit: str = "angstrom") -> "MolecularSystem":
        """Return a new system with replacement coordinates; original is unchanged."""
        return MolecularSystem(
            name=self.name,
            topology=self.topology,
            coordinates=coordinates,
            metadata=dict(self.metadata),
            coordinate_unit=unit,
        )

    def select_atoms(self, indices: Sequence[int], *, name: str | None = None) -> "MolecularSystem":
        """Return a new system containing selected atoms and internal bonds only."""
        selected = tuple(indices)
        if not selected:
            raise ValueError("At least one atom index must be selected")
        if any(isinstance(i, bool) or not isinstance(i, int) for i in selected):
            raise TypeError("Atom selections must contain integer indices")
        if len(set(selected)) != len(selected):
            raise ValueError("Atom selection contains duplicate indices")
        if any(i < 0 or i >= self.atom_count for i in selected):
            raise IndexError("Atom selection contains an out-of-range index")
        old_to_new = {old: new for new, old in enumerate(selected)}
        atoms = []
        for new_index, old_index in enumerate(selected):
            original = self.topology.atoms[old_index]
            atoms.append(Atom(
                index=new_index,
                name=original.name,
                element=original.element,
                residue_name=original.residue_name,
                residue_number=original.residue_number,
                chain_id=original.chain_id,
                insertion_code=original.insertion_code,
                altloc=original.altloc,
                serial=original.serial,
                source_index=(original.source_index if original.source_index is not None else old_index),
                formal_charge=original.formal_charge,
                mass_da=original.mass_da,
                atom_type=original.atom_type,
            ))
        bonds = [
            Bond(old_to_new[b.atom_i], old_to_new[b.atom_j], b.order, b.kind)
            for b in self.topology.bonds
            if b.atom_i in old_to_new and b.atom_j in old_to_new
        ]
        metadata = dict(self.metadata)
        metadata["selection_source_atom_indices"] = list(selected)
        return MolecularSystem(
            name=name or f"{self.name}_selection",
            topology=MolecularTopology(tuple(atoms), tuple(bonds)),
            coordinates=self.coordinates[list(selected)],
            metadata=metadata,
        )

    def to_dict(self, *, include_coordinates: bool = True) -> dict[str, Any]:
        """Return a JSON-compatible representation with explicit Angstrom units."""
        result: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "name": self.name,
            "coordinate_unit": "angstrom",
            "atoms": [asdict(atom) for atom in self.topology.atoms],
            "bonds": [asdict(bond) for bond in self.topology.bonds],
            "metadata": deepcopy(dict(self.metadata)),
        }
        if include_coordinates:
            result["coordinates"] = self.coordinates.tolist()
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MolecularSystem":
        """Construct from schema-versioned JSON-compatible data."""
        if not isinstance(payload, Mapping):
            raise TypeError("System payload must be a mapping")
        version = payload.get("schema_version")
        if version != _SCHEMA_VERSION:
            raise ValueError(f"Unsupported molecular-system schema version: {version!r}")
        required = {"name", "atoms", "bonds", "coordinates"}
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"Missing required system fields: {sorted(missing)}")
        atoms = tuple(Atom(**item) for item in payload["atoms"])
        bonds = tuple(Bond(**item) for item in payload["bonds"])
        topology = MolecularTopology(atoms=atoms, bonds=bonds)
        return cls(
            name=payload["name"],
            topology=topology,
            coordinates=payload["coordinates"],
            metadata=payload.get("metadata", {}),
            coordinate_unit=payload.get("coordinate_unit", "angstrom"),
        )
