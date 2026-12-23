"""SDF/MOL structure reader using RDKit for chemical topology."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from molarch.core import Atom, Bond, MolecularSystem, MolecularTopology


def _prop(obj, names: tuple[str, ...], default: str | None = None) -> str | None:
    for name in names:
        if obj.HasProp(name):
            value = obj.GetProp(name).strip()
            if value:
                return value
    return default


def _int_or_default(value: str | None, default: int) -> int | str:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return value


def load_sdf(
    path: str | Path,
    *,
    name: str | None = None,
    record_index: int = 0,
    remove_hydrogens: bool = False,
    sanitize: bool = True,
) -> MolecularSystem:
    """Load one SDF/MOL record into a :class:`MolecularSystem`.

    Atom/bond connectivity and bond orders are taken from the SDF through
    RDKit. Coordinates are interpreted as Angstroms. Existing hydrogens are
    preserved unless ``remove_hydrogens=True``; no hydrogens are added.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if isinstance(record_index, bool) or not isinstance(record_index, int) or record_index < 0:
        raise ValueError("record_index must be a non-negative integer")

    try:
        from rdkit import Chem
    except ImportError as exc:  # pragma: no cover - package dependency normally provides RDKit
        raise RuntimeError("RDKit is required to read SDF/MOL files") from exc

    supplier = Chem.SDMolSupplier(
        str(source),
        sanitize=bool(sanitize),
        removeHs=False,
        strictParsing=True,
    )
    molecule = None
    for current_index, candidate in enumerate(supplier):
        if current_index == record_index:
            molecule = candidate
            break
    if molecule is None:
        raise ValueError(f"SDF record {record_index} is missing or could not be parsed in {source}")
    if molecule.GetNumAtoms() == 0:
        raise ValueError("SDF molecule contains no atoms")
    if molecule.GetNumConformers() == 0:
        raise ValueError("SDF molecule has no 3D/2D coordinate conformer")

    molecule = Chem.Mol(molecule)
    for index, atom in enumerate(molecule.GetAtoms()):
        atom.SetIntProp("_MolArchSourceIndex", index)
    original_atom_count = molecule.GetNumAtoms()
    if remove_hydrogens:
        molecule = Chem.RemoveHs(molecule)
    if molecule.GetNumAtoms() == 0:
        raise ValueError("No atoms remain after hydrogen removal")

    conformer = molecule.GetConformer()
    coordinates = np.asarray(conformer.GetPositions(), dtype=np.float64)
    if coordinates.shape != (molecule.GetNumAtoms(), 3) or not np.isfinite(coordinates).all():
        raise ValueError("SDF coordinates must be finite with shape (number_of_atoms, 3)")

    mol_name = name or _prop(molecule, ("_Name",), source.stem) or source.stem
    molecule_residue = _prop(molecule, ("_TriposResidueName", "_MolArchResidueName"), "LIG") or "LIG"
    molecule_residue_number = _int_or_default(
        _prop(molecule, ("_TriposResidueNumber", "_MolArchResidueNumber"), "1"), 1
    )
    molecule_chain = _prop(molecule, ("_TriposChainId", "_MolArchChainId"), "") or ""

    atoms: list[Atom] = []
    original_names: list[str] = []
    name_counts: dict[str, int] = {}
    for index, atom in enumerate(molecule.GetAtoms()):
        pdb_info = atom.GetPDBResidueInfo()
        symbol = atom.GetSymbol()
        original_name = None
        if pdb_info is not None:
            original_name = pdb_info.GetName().strip()
        if not original_name:
            original_name = _prop(atom, ("_TriposAtomName", "atom_name", "name"))
        if not original_name:
            count = name_counts.get(symbol, 0) + 1
            name_counts[symbol] = count
            original_name = f"{symbol}{count}"
        unique_name = original_name
        if unique_name in name_counts and name_counts[unique_name] > 0:
            # Atom names are labels, not chemical identity. Keep duplicates unique
            # while retaining original names in source metadata.
            unique_name = f"{original_name}_{index + 1}"
        name_counts[original_name] = name_counts.get(original_name, 0) + 1
        original_names.append(original_name)

        residue_name = molecule_residue
        residue_number = molecule_residue_number
        chain_id = molecule_chain
        insertion_code = ""
        altloc = ""
        serial = index + 1
        if pdb_info is not None:
            residue_name = pdb_info.GetResidueName().strip() or residue_name
            residue_number = _int_or_default(pdb_info.GetResidueNumber().strip(), 1)
            chain_id = pdb_info.GetChainId().strip() or chain_id
            insertion_code = pdb_info.GetInsertionCode().strip()
            altloc = pdb_info.GetAltLoc().strip()
            if pdb_info.GetSerialNumber() > 0:
                serial = int(pdb_info.GetSerialNumber())

        try:
            source_index = atom.GetIntProp("_MolArchSourceIndex")
        except (KeyError, ValueError):
            source_index = index

        mass = float(atom.GetMass())
        atoms.append(Atom(
            index=index,
            name=unique_name,
            element=symbol,
            residue_name=residue_name,
            residue_number=residue_number,
            chain_id=chain_id,
            insertion_code=insertion_code,
            altloc=altloc,
            serial=serial,
            source_index=source_index,
            formal_charge=int(atom.GetFormalCharge()),
            mass_da=mass if mass > 0 else None,
        ))

    bonds: list[Bond] = []
    for bond in molecule.GetBonds():
        order = float(bond.GetBondTypeAsDouble())
        if not np.isfinite(order) or order <= 0:
            raise ValueError(f"Unsupported SDF bond type at atoms {bond.GetBeginAtomIdx()}-{bond.GetEndAtomIdx()}")
        bonds.append(Bond(
            atom_i=int(bond.GetBeginAtomIdx()),
            atom_j=int(bond.GetEndAtomIdx()),
            order=order,
            kind=str(bond.GetBondType()),
        ))

    properties = {}
    for prop_name in molecule.GetPropNames(includePrivate=False, includeComputed=False):
        properties[prop_name] = molecule.GetProp(prop_name)

    metadata = {
        "source_format": "SDF",
        "source_file": source.name,
        "record_index": record_index,
        "original_atom_count": original_atom_count,
        "hydrogens_removed": bool(remove_hydrogens),
        "original_atom_names": original_names,
        "sd_properties": properties,
        "connectivity_status": "sdf_bonds",
        "warnings": [],
    }
    return MolecularSystem(
        name=mol_name,
        topology=MolecularTopology(tuple(atoms), tuple(bonds)),
        coordinates=coordinates,
        metadata=metadata,
        coordinate_unit="angstrom",
    )
