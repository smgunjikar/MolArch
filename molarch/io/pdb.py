"""PDB structure reader for MolArch.

Coordinates are read in Angstroms. Only connectivity explicitly supplied by
PDB CONECT records is retained; missing protein bonds are never guessed.
Alternate locations are resolved deterministically by preferring blank, then
'A', then the highest-occupancy remaining conformer for each atom identity.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np

from molarch.core import Atom, Bond, MolecularSystem, MolecularTopology

_WATER_NAMES = {"HOH", "WAT", "H2O", "DOD"}


def _parse_residue_number(value: str) -> int | str:
    text = value.strip()
    if not text:
        raise ValueError("PDB atom record has an empty residue sequence number")
    try:
        return int(text)
    except ValueError:
        return text


def _parse_float(field: str, label: str, line_number: int, *, default: float | None = None) -> float:
    text = field.strip()
    if not text and default is not None:
        return default
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {label} on PDB line {line_number}: {field!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Non-finite {label} on PDB line {line_number}")
    return value


def load_pdb(
    path: str | Path,
    *,
    name: str | None = None,
    model_index: int = 0,
    include_hetero: bool = True,
    include_water: bool = False,
    altloc_policy: Literal["prefer_blank_A", "first"] = "prefer_blank_A",
) -> MolecularSystem:
    """Load one PDB model into a :class:`MolecularSystem`.

    Parameters
    ----------
    path:
        PDB file path. Only ATOM/HETATM coordinates are loaded.
    model_index:
        Zero-based MODEL ordinal. For files without MODEL records, only 0 is valid.
    include_hetero:
        Include HETATM records (except water unless ``include_water=True``).
    include_water:
        Include common water residue names when hetero records are enabled.
    altloc_policy:
        ``prefer_blank_A`` chooses one conformer per atom identity; ``first`` keeps
        the first record encountered for each identity.

    Notes
    -----
    Element symbols must be present in PDB columns 77-78. No atom-name-based
    element inference is performed. CONECT records are optional and generally
    do not provide a complete standard protein topology. A result with no
    CONECT bonds is a coordinate/atom inventory, not an MD-ready topology.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if isinstance(model_index, bool) or not isinstance(model_index, int) or model_index < 0:
        raise ValueError("model_index must be a non-negative zero-based integer")
    if altloc_policy not in {"prefer_blank_A", "first"}:
        raise ValueError("altloc_policy must be 'prefer_blank_A' or 'first'")

    records: list[dict] = []
    conect_pairs: list[tuple[int, int]] = []
    has_model_records = False
    model_ordinal = -1
    active_model: int | None = 0

    with source.open("r", encoding="ascii", errors="replace") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.rstrip("\r\n")
            record_name = line[0:6].strip().upper() if line else ""

            if record_name == "MODEL":
                has_model_records = True
                model_ordinal += 1
                active_model = model_ordinal
                continue
            if record_name == "ENDMDL":
                if has_model_records:
                    active_model = None
                continue

            if record_name == "CONECT":
                payload = line[6:]
                fields = [payload[i:i + 5].strip() for i in range(0, len(payload), 5)]
                fields = [field for field in fields if field]
                if len(fields) >= 2:
                    try:
                        central = int(fields[0])
                        for target in fields[1:]:
                            conect_pairs.append((central, int(target)))
                    except ValueError as exc:
                        raise ValueError(f"Invalid CONECT serial on PDB line {line_number}") from exc
                continue

            if record_name not in {"ATOM", "HETATM"}:
                continue
            if has_model_records and active_model != model_index:
                continue
            if not has_model_records and model_index != 0:
                continue
            if record_name == "HETATM" and not include_hetero:
                continue
            if len(line) < 54:
                raise ValueError(f"PDB atom record is too short on line {line_number}")

            serial_text = line[6:11].strip()
            atom_name = line[12:16].strip()
            altloc = line[16:17].strip()
            residue_name = line[17:20].strip()
            chain_id = line[21:22].strip()
            residue_number = _parse_residue_number(line[22:26])
            insertion_code = line[26:27].strip()
            if not serial_text or not atom_name or not residue_name:
                raise ValueError(f"Missing serial, atom name or residue name on PDB line {line_number}")
            try:
                serial = int(serial_text)
            except ValueError as exc:
                raise ValueError(f"Unsupported non-integer PDB atom serial on line {line_number}") from exc

            x = _parse_float(line[30:38], "x coordinate", line_number)
            y = _parse_float(line[38:46], "y coordinate", line_number)
            z = _parse_float(line[46:54], "z coordinate", line_number)
            occupancy = _parse_float(line[54:60], "occupancy", line_number, default=0.0) if len(line) >= 60 else 0.0
            element = line[76:78].strip() if len(line) >= 78 else ""
            if not element:
                raise ValueError(
                    f"Missing element symbol in PDB columns 77-78 on line {line_number} "
                    f"(atom {atom_name!r}, residue {residue_name}{residue_number}); "
                    "element inference is intentionally disabled."
                )
            if residue_name.upper() in _WATER_NAMES and not include_water:
                continue

            records.append({
                "serial": serial,
                "atom_name": atom_name,
                "altloc": altloc,
                "residue_name": residue_name,
                "residue_number": residue_number,
                "chain_id": chain_id,
                "insertion_code": insertion_code,
                "element": element,
                "xyz": (x, y, z),
                "occupancy": occupancy,
                "record_type": record_name,
                "line_number": line_number,
            })

    if not records:
        raise ValueError(f"No eligible ATOM/HETATM records found in {source}")
    if has_model_records and model_index > model_ordinal:
        raise ValueError(f"Requested model_index={model_index}, but file contains {model_ordinal + 1} models")

    # Resolve alternate conformations deterministically by structural atom identity.
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        key = (
            record["chain_id"], record["residue_number"], record["insertion_code"],
            record["residue_name"], record["atom_name"],
        )
        grouped[key].append(record)

    selected: list[dict] = []
    for group in grouped.values():
        if altloc_policy == "first":
            chosen = group[0]
        else:
            # Blank altloc is shared/common; otherwise prefer A, then occupancy.
            chosen = min(
                enumerate(group),
                key=lambda item: (
                    0 if not item[1]["altloc"] else 1 if item[1]["altloc"] == "A" else 2,
                    -item[1]["occupancy"],
                    item[0],
                ),
            )[1]
        selected.append(chosen)

    # Preserve original coordinate-file order after conformer selection.
    selected.sort(key=lambda item: item["line_number"])
    serial_to_index: dict[int, int] = {}
    atoms: list[Atom] = []
    coordinates: list[tuple[float, float, float]] = []
    atom_record_types: list[str] = []
    atom_altlocs: list[str] = []
    source_serials: list[int] = []

    for index, record in enumerate(selected):
        serial = record["serial"]
        if serial in serial_to_index:
            raise ValueError(f"Duplicate selected PDB atom serial {serial}; resolve input before loading")
        serial_to_index[serial] = index
        atoms.append(Atom(
            index=index,
            name=record["atom_name"],
            element=record["element"],
            residue_name=record["residue_name"],
            residue_number=record["residue_number"],
            chain_id=record["chain_id"],
            insertion_code=record["insertion_code"],
            altloc=record["altloc"],
            serial=serial,
            source_index=record["line_number"],
        ))
        coordinates.append(record["xyz"])
        atom_record_types.append(record["record_type"])
        atom_altlocs.append(record["altloc"])
        source_serials.append(serial)

    bonds: list[Bond] = []
    seen_pairs: set[tuple[int, int]] = set()
    unresolved_conect: list[tuple[int, int]] = []
    for serial_i, serial_j in conect_pairs:
        if serial_i not in serial_to_index or serial_j not in serial_to_index:
            unresolved_conect.append((serial_i, serial_j))
            continue
        atom_i = serial_to_index[serial_i]
        atom_j = serial_to_index[serial_j]
        pair = tuple(sorted((atom_i, atom_j)))
        if pair[0] == pair[1] or pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        bonds.append(Bond(atom_i, atom_j, order=1.0, kind="PDB_CONECT"))

    warnings: list[str] = []
    if not conect_pairs:
        connectivity_status = "no_conect_records"
        warnings.append(
            "No PDB CONECT records were present. Bonds were not inferred; this structure "
            "must not be treated as an MD-ready chemical topology."
        )
    else:
        connectivity_status = "explicit_conect_only"
        if unresolved_conect:
            warnings.append(f"{len(unresolved_conect)} CONECT references could not be resolved to selected atoms")
        warnings.append(
            "PDB CONECT connectivity may be incomplete and bond orders are not established; "
            "validate against authoritative chemical/topology templates before MD use."
        )

    system_name = name or source.stem
    metadata = {
        "source_format": "PDB",
        "source_file": source.name,
        "model_index": model_index,
        "altloc_policy": altloc_policy,
        "include_hetero": bool(include_hetero),
        "include_water": bool(include_water),
        "atom_record_types": atom_record_types,
        "atom_altlocs": atom_altlocs,
        "source_atom_serials": source_serials,
        "connectivity_status": connectivity_status,
        "unresolved_conect_references": [list(pair) for pair in unresolved_conect],
        "warnings": warnings,
    }
    return MolecularSystem(
        name=system_name,
        topology=MolecularTopology(tuple(atoms), tuple(bonds)),
        coordinates=np.asarray(coordinates, dtype=np.float64),
        metadata=metadata,
        coordinate_unit="angstrom",
    )
