
"""
MolArch V3 Unified Interaction Backend.

Preserves verified chemical interactions and
geometric warnings without changing molecular
coordinates or reclassifying interactions.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import math

import numpy as np
from rdkit import Chem


SCHEMA_VERSION = "1.0.0"

COORDINATE_TOLERANCE_A = 0.002

INTERACTION_STYLES = {
    "HBAcceptor": {
        "label": "Candidate hydrogen bond",
        "color": "#32965D",
        "line_width": 3.0,
        "priority": 1,
    },
    "HBDonor": {
        "label": "Candidate hydrogen bond",
        "color": "#32965D",
        "line_width": 3.0,
        "priority": 1,
    },
    "Hydrophobic": {
        "label": "Hydrophobic interaction",
        "color": "#D39B32",
        "line_width": 2.5,
        "priority": 2,
    },
    "VdWContact": {
        "label": "Van der Waals contact",
        "color": "#8197A8",
        "line_width": 1.0,
        "priority": 3,
    },
    "geometric_overlap": {
        "label": "Geometric overlap",
        "color": "#D94848",
        "line_width": 3.0,
        "priority": 0,
    },
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    with Path(path).open(
        "r", encoding="utf-8-sig"
    ) as handle:

        return json.load(handle)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify_hash(path, expected):

    require(
        isinstance(expected, str)
        and len(expected) == 64,
        f"Invalid expected hash: {path}"
    )

    observed = sha256_file(path)

    require(
        observed.lower() == expected.lower(),
        f"Source hash mismatch: {path}"
    )

    return observed


def load_sdf(path):

    supplier = Chem.SDMolSupplier(
        str(path),
        removeHs=False,
        sanitize=True
    )

    molecules = list(supplier)

    require(
        len(molecules) == 1
        and molecules[0] is not None,
        f"Expected one valid molecule: {path}"
    )

    mol = molecules[0]

    validate_coordinates(mol)

    return mol


def load_protein_binary(path):

    # Only load locally generated, trusted RDKit
    # binary files from the MolArch workflow.

    mol = Chem.Mol(Path(path).read_bytes())

    require(
        mol is not None,
        f"Invalid RDKit molecule: {path}"
    )

    validate_coordinates(mol)

    return mol


def validate_coordinates(mol):

    require(
        mol.GetNumConformers() == 1,
        "Expected exactly one conformer"
    )

    positions = np.asarray(
        mol.GetConformer().GetPositions(),
        dtype=float
    )

    require(
        positions.shape == (
            mol.GetNumAtoms(), 3
        ),
        "Unexpected coordinate shape"
    )

    require(
        np.isfinite(positions).all(),
        "Non-finite molecular coordinates"
    )

    return positions


def atom_record(mol, index):

    require(
        0 <= index < mol.GetNumAtoms(),
        f"Atom index out of range: {index}"
    )

    atom = mol.GetAtomWithIdx(index)

    xyz = mol.GetConformer().GetAtomPosition(
        index
    )

    result = {
        "index": int(index),
        "element": atom.GetSymbol(),
        "atomic_number": atom.GetAtomicNum(),
        "xyz": [
            float(xyz.x),
            float(xyz.y),
            float(xyz.z)
        ],
        "is_hydrogen": (
            atom.GetAtomicNum() == 1
        ),
    }

    info = atom.GetPDBResidueInfo()

    if info is not None:

        result.update({
            "atom_name": info.GetName().strip(),
            "serial": info.GetSerialNumber(),
            "residue": info.GetResidueName().strip(),
            "resid": info.GetResidueNumber(),
            "chain": info.GetChainId().strip(),
            "icode": info.GetInsertionCode().strip(),
        })

    return result


def residue_label(atom):

    label = (
        f"{atom['residue']}"
        f"{atom['resid']}"
        f"{atom['icode']}"
    )

    if atom["chain"]:
        label += f".{atom['chain']}"

    return label


def distance_A(first, second):

    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)

    require(
        a.shape == (3,)
        and b.shape == (3,),
        "Invalid atom coordinates"
    )

    require(
        np.isfinite(a).all()
        and np.isfinite(b).all(),
        "Non-finite atom coordinates"
    )

    return float(np.linalg.norm(a - b))


def read_pdb_heavy_atoms(path):

    atoms = []

    with Path(path).open(
        "r", encoding="utf-8"
    ) as handle:

        for line in handle:

            if not line.startswith(
                ("ATOM  ", "HETATM")
            ):
                continue

            element = line[76:78].strip()

            require(
                bool(element),
                f"Missing PDB element: {line}"
            )

            if element.upper() in {"H", "D"}:
                continue

            atoms.append({
                "index": len(atoms),
                "serial": int(line[6:11]),
                "atom_name": line[12:16].strip(),
                "residue": line[17:20].strip(),
                "chain": line[21:22].strip(),
                "resid": int(line[22:26]),
                "icode": line[26:27].strip(),
                "element": element,
                "xyz": [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ],
            })

    require(bool(atoms), "No PDB heavy atoms")

    return atoms


def protein_identity(atom):

    return (
        atom["chain"],
        atom["resid"],
        atom["icode"],
        atom["residue"],
        atom["atom_name"],
        atom["element"].upper(),
    )


def map_protein_heavy_atoms(
    prepared,
    normalized_atoms,
    tolerance
):

    lookup = {}

    for atom in normalized_atoms:

        key = protein_identity(atom)

        require(
            key not in lookup,
            f"Ambiguous protein identity: {key}"
        )

        lookup[key] = atom

    mapping = {}
    errors = []
    used = set()

    for atom in prepared.GetAtoms():

        if atom.GetAtomicNum() == 1:
            continue

        record = atom_record(
            prepared, atom.GetIdx()
        )

        key = protein_identity(record)

        require(
            key in lookup,
            f"Protein atom not mapped: {key}"
        )

        target = lookup[key]

        require(
            target["index"] not in used,
            f"Duplicate protein mapping: {key}"
        )

        error = distance_A(
            record["xyz"],
            target["xyz"]
        )

        require(
            error <= tolerance,
            f"Protein mapping error: {key}, "
            f"{error:.6f} A"
        )

        mapping[atom.GetIdx()] = target

        used.add(target["index"])

        errors.append(error)

    require(
        len(mapping) == len(normalized_atoms),
        "Incomplete protein heavy-atom mapping"
    )

    return mapping, max(errors, default=0.0)


def map_ligand_heavy_atoms(
    prepared,
    normalized,
    tolerance
):

    targets = [
        atom_record(normalized, a.GetIdx())
        for a in normalized.GetAtoms()
        if a.GetAtomicNum() != 1
    ]

    mapping = {}
    used = set()
    errors = []

    for atom in prepared.GetAtoms():

        if atom.GetAtomicNum() == 1:
            continue

        record = atom_record(
            prepared, atom.GetIdx()
        )

        candidates = []

        for target in targets:

            if (
                record["element"]
                != target["element"]
            ):
                continue

            error = distance_A(
                record["xyz"],
                target["xyz"]
            )

            if error <= tolerance:

                candidates.append(
                    (target, error)
                )

        require(
            len(candidates) == 1,
            "Missing or ambiguous ligand mapping "
            f"for atom {atom.GetIdx()}"
        )

        target, error = candidates[0]

        require(
            target["index"] not in used,
            "Duplicate ligand mapping"
        )

        mapping[atom.GetIdx()] = target

        used.add(target["index"])

        errors.append(error)

    require(
        len(mapping) == len(targets),
        "Incomplete ligand heavy-atom mapping"
    )

    return mapping, max(errors, default=0.0)


def load_verified_csv(path):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        return list(csv.DictReader(handle))


def optional_float(value):

    if value is None or value == "":
        return None

    result = float(value)

    require(
        math.isfinite(result),
        "Non-finite numerical value"
    )

    return result


def validate_angle(angle):

    if angle is not None:

        require(
            0.0 <= angle <= 180.0,
            f"Invalid angle: {angle}"
        )


def build_unified_dataset(
    complex_id,
    verified_json,
    verified_csv,
    fingerprint_json,
    protein_report,
    atomic_report,
    prepared_ligand_path,
    prepared_protein_path,
    normalized_ligand_path,
    normalized_protein_path,
):

    verified = read_json(verified_json)

    preparation = read_json(protein_report)

    atomic = read_json(atomic_report)

    fingerprint = read_json(fingerprint_json)

    for source in (
        verified,
        preparation,
        atomic,
        fingerprint
    ):

        require(
            source["complex"] == complex_id,
            "Complex identity mismatch"
        )

    require(
        verified["status"]
        == "PASS_MAPPING_GEOMETRY",
        "Interaction verification has not passed"
    )

    require(
        preparation["status"]
        == "PASS_CANDIDATE",
        "Protein preparation has not passed"
    )

    require(
        atomic["status"]
        == "PASS_ATOMIC_GEOMETRY",
        "Atomic geometry has not passed"
    )

    require(
        verified["failed_interactions"] == 0,
        "Failed chemical interaction records"
    )

    verify_hash(
        fingerprint_json,
        verified["source_fingerprint_sha256"]
    )

    verify_hash(
        prepared_ligand_path,
        preparation["output_sha256"]["ligand"]
    )

    verify_hash(
        prepared_protein_path,
        preparation["output_sha256"][
            "protein_binary"
        ]
    )

    verify_hash(
        normalized_ligand_path,
        preparation["input_files"][
            "ligand_sha256"
        ]
    )

    verify_hash(
        normalized_protein_path,
        preparation["input_files"][
            "protein_sha256"
        ]
    )

    prepared_ligand = load_sdf(
        prepared_ligand_path
    )

    prepared_protein = load_protein_binary(
        prepared_protein_path
    )

    normalized_ligand = load_sdf(
        normalized_ligand_path
    )

    normalized_protein = read_pdb_heavy_atoms(
        normalized_protein_path
    )

    require(
        prepared_ligand.GetNumAtoms()
        == verified["ligand_atoms"],
        "Prepared ligand atom count mismatch"
    )

    require(
        prepared_protein.GetNumAtoms()
        == verified["protein_atoms"],
        "Prepared protein atom count mismatch"
    )

    ligand_map, ligand_error = (
        map_ligand_heavy_atoms(
            prepared_ligand,
            normalized_ligand,
            COORDINATE_TOLERANCE_A
        )
    )

    protein_map, protein_error = (
        map_protein_heavy_atoms(
            prepared_protein,
            normalized_protein,
            COORDINATE_TOLERANCE_A
        )
    )

    csv_rows = load_verified_csv(
        verified_csv
    )

    require(
        len(csv_rows)
        == verified["verified_interactions"]
        == verified["input_interactions"]
        == len(verified["interactions"])
        == len(fingerprint["interactions"]),
        "Interaction count mismatch"
    )

    fingerprint_by_id = {
        row["interaction_id"]: row
        for row in fingerprint["interactions"]
    }

    verified_by_id = {
        row["interaction_id"]: row
        for row in verified["interactions"]
    }

    require(
        len(fingerprint_by_id) == len(csv_rows)
        and len(verified_by_id) == len(csv_rows),
        "Duplicate or missing interaction IDs"
    )

    require(
        set(fingerprint_by_id)
        == set(verified_by_id),
        "Fingerprint and verification ID mismatch"
    )

    records = []
    seen = set()
    distance_errors = []

    for row in csv_rows:

        interaction_id = row["interaction_id"]

        require(
            interaction_id not in seen,
            f"Duplicate ID: {interaction_id}"
        )

        seen.add(interaction_id)

        require(
            interaction_id in verified_by_id,
            f"Missing verified ID: {interaction_id}"
        )

        source = fingerprint_by_id[
            interaction_id
        ]

        verified_source = verified_by_id[
            interaction_id
        ]

        kind = row["interaction_type"]

        require(
            kind in INTERACTION_STYLES
            and kind != "geometric_overlap",
            f"Unsupported chemical type: {kind}"
        )

        require(
            kind == source["interaction_type"],
            f"Interaction type mismatch: "
            f"{interaction_id}"
        )

        require(
            row["status"]
            == "MAPPING_GEOMETRY_VERIFIED",
            f"Unverified record: {interaction_id}"
        )

        ligand_index = int(
            row["ligand_atom_index"]
        )

        protein_index = int(
            row["protein_atom_index"]
        )

        parent_indices = source["metadata"][
            "parent_indices"
        ]

        require(
            ligand_index in parent_indices["ligand"]
            and protein_index
            in parent_indices["protein"],
            f"Fingerprint anchor mismatch: "
            f"{interaction_id}"
        )

        ligand = atom_record(
            prepared_ligand,
            ligand_index
        )

        protein = atom_record(
            prepared_protein,
            protein_index
        )

        require(
            ligand["element"]
            == row["ligand_element"],
            f"Ligand element mismatch: "
            f"{interaction_id}"
        )

        require(
            protein["element"]
            == row["protein_element"],
            f"Protein element mismatch: "
            f"{interaction_id}"
        )

        require(
            protein["atom_name"]
            == row["protein_atom_name"],
            f"Protein atom name mismatch: "
            f"{interaction_id}"
        )

        label = residue_label(protein)

        require(
            label == row["protein_residue"]
            == source["protein_residue"],
            f"Residue identity mismatch: "
            f"{interaction_id}"
        )

        reported_distance = optional_float(
            row["distance_A"]
        )

        require(
            reported_distance is not None
            and reported_distance > 0,
            "Invalid reported distance"
        )

        observed_distance = distance_A(
            ligand["xyz"],
            protein["xyz"]
        )

        error = abs(
            observed_distance - reported_distance
        )

        require(
            error <= COORDINATE_TOLERANCE_A,
            f"Distance mismatch: "
            f"{interaction_id}, {error:.6f} A"
        )

        distance_errors.append(error)

        angle = optional_float(
            row["DHA_angle_deg"]
        )

        validate_angle(angle)

        if kind == "HBAcceptor":

            require(
                ligand["element"] == "O"
                and protein["element"]
                in {"N", "O", "S"},
                f"Unexpected acceptor anchors: "
                f"{interaction_id}"
            )

            require(
                angle is not None,
                "Hydrogen-bond angle missing"
            )

        heavy_only = not (
            ligand["is_hydrogen"]
            or protein["is_hydrogen"]
        )

        records.append({
            "interaction_id": interaction_id,
            "interaction_type": kind,
            "layer": "chemical",
            "protein_residue": label,
            "ligand": ligand,
            "protein": protein,
            "ligand_normalized_atom": (
                ligand_map.get(ligand_index)
            ),
            "protein_normalized_atom": (
                protein_map.get(protein_index)
            ),
            "distance_A": observed_distance,
            "reported_distance_A": (
                reported_distance
            ),
            "distance_error_A": error,
            "DHA_angle_deg": angle,
            "angle_independently_recomputed": False,
            "heavy_atom_renderable": heavy_only,
            "all_atom_renderable": True,
            "evidence_status": (
                "MAPPING_GEOMETRY_VERIFIED"
            ),
            "chemical_status": "CANDIDATE",
            "style": INTERACTION_STYLES[kind],
            "source_metadata": source["metadata"],
            "source_verified_record": (
                verified_source
            ),
        })

    require(
        seen == set(verified_by_id),
        "Incomplete CSV interaction coverage"
    )

    counts = dict(Counter(
        record["interaction_type"]
        for record in records
    ))

    require(
        counts == verified["interaction_counts"],
        "Verified interaction count mismatch"
    )

    require(
        counts == fingerprint["interaction_counts"],
        "Fingerprint interaction count mismatch"
    )

    geometric_records = []

    for index, row in enumerate(
        atomic["steric_records"],
        start=1
    ):

        ligand_index = int(
            row["ligand_atom_index"]
        )

        require(
            0 <= ligand_index
            < normalized_ligand.GetNumAtoms(),
            "Invalid geometric ligand index"
        )

        ligand = atom_record(
            normalized_ligand,
            ligand_index
        )

        require(
            ligand["element"]
            == row["ligand_element"],
            "Geometric ligand element mismatch"
        )

        require(
            distance_A(
                ligand["xyz"],
                row["ligand_xyz"]
            ) <= COORDINATE_TOLERANCE_A,
            "Geometric ligand mapping mismatch"
        )

        candidates = [
            atom for atom in normalized_protein
            if atom["serial"]
            == row["protein_serial"]
        ]

        require(
            len(candidates) == 1,
            "Ambiguous geometric protein atom"
        )

        protein = candidates[0]

        require(
            protein["atom_name"]
            == row["protein_atom"]
            and protein["element"]
            == row["protein_element"]
            and residue_label(protein)
            == row["residue"],
            "Geometric protein identity mismatch"
        )

        require(
            distance_A(
                protein["xyz"],
                row["protein_xyz"]
            ) <= COORDINATE_TOLERANCE_A,
            "Geometric protein mapping mismatch"
        )

        observed = distance_A(
            ligand["xyz"],
            protein["xyz"]
        )

        require(
            abs(observed - row["distance_A"])
            <= COORDINATE_TOLERANCE_A,
            "Geometric distance mismatch"
        )

        geometric_records.append({
            "interaction_id": (
                f"GEO_{index:05d}"
            ),
            "interaction_type": (
                "geometric_overlap"
            ),
            "layer": "geometric",
            "protein_residue": row["residue"],
            "ligand": ligand,
            "protein": protein,
            "distance_A": observed,
            "overlap_A": row["overlap_A"],
            "severity": row["severity"],
            "heavy_atom_renderable": True,
            "all_atom_renderable": True,
            "evidence_status": (
                "GEOMETRIC_WARNING"
            ),
            "energetic_validation": False,
            "style": INTERACTION_STYLES[
                "geometric_overlap"
            ],
        })

    require(
        len(geometric_records)
        == atomic["steric_analysis"][
            "overlap_count"
        ],
        "Geometric overlap count mismatch"
    )

    heavy_records = [
        row for row in records
        if row["heavy_atom_renderable"]
    ]

    sources = {
        "verified_json": verified_json,
        "verified_csv": verified_csv,
        "fingerprint_json": fingerprint_json,
        "protein_report": protein_report,
        "atomic_report": atomic_report,
        "prepared_ligand": prepared_ligand_path,
        "prepared_protein": prepared_protein_path,
        "normalized_ligand": normalized_ligand_path,
        "normalized_protein": normalized_protein_path,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "complex": complex_id,
        "status": "PASS_UNIFIED_ANCHOR_MAPPING",
        "protonation_validated": False,
        "topology_independently_validated": False,
        "publication_ready": False,
        "coordinate_tolerance_A": (
            COORDINATE_TOLERANCE_A
        ),
        "mapping": {
            "ligand_heavy_atoms": len(ligand_map),
            "protein_heavy_atoms": len(protein_map),
            "ligand_max_error_A": ligand_error,
            "protein_max_error_A": protein_error,
            "interaction_max_distance_error_A": max(
                distance_errors, default=0.0
            ),
        },
        "counts": {
            "chemical_records": len(records),
            "chemical_types": counts,
            "heavy_atom_renderable": len(
                heavy_records
            ),
            "hydrogen_involving": (
                len(records) - len(heavy_records)
            ),
            "geometric_warnings": len(
                geometric_records
            ),
            "chemical_residues": sorted({
                row["protein_residue"]
                for row in records
            }),
        },
        "sources": {
            key: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for key, path in sources.items()
        },
        "chemical_interactions": records,
        "geometric_warnings": geometric_records,
        "scientific_limitations": [
            "Chemical classifications are candidates.",
            "Protonation is not independently validated.",
            "Protein bond orders are not independently validated.",
            "Hydrogen-bond angles are inherited from the verification pipeline.",
            "Geometric overlap is not an energetic calculation.",
            "Docked poses are not experimental binding evidence.",
        ],
    }


def select_interactions(
    dataset,
    mode="heavy",
    types=None,
    include_geometric=False,
):

    require(
        mode in {"heavy", "all"},
        f"Unsupported rendering mode: {mode}"
    )

    require(
        dataset["status"]
        == "PASS_UNIFIED_ANCHOR_MAPPING",
        "Unified dataset has not passed"
    )

    records = list(
        dataset["chemical_interactions"]
    )

    if include_geometric:

        records.extend(
            dataset["geometric_warnings"]
        )

    field = (
        "heavy_atom_renderable"
        if mode == "heavy"
        else "all_atom_renderable"
    )

    return sorted(
        [
            record for record in records
            if record[field]
            and (
                types is None
                or record["interaction_type"]
                in types
            )
        ],
        key=lambda record: (
            record["style"]["priority"],
            record["distance_A"],
            record["interaction_id"]
        )
    )
