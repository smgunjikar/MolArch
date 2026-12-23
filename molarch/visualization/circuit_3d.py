
"""
MolArch MIC V3 3D spatial backend.

Uses original normalized docked coordinates.
Validates interaction endpoints and distances.
Does not optimize or modify molecular geometry.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from molarch.visualization.structure import (
    resolve_complex,
    load_protein_atoms,
    load_ligand,
    atom_coordinates,
)

from molarch.visualization.integration import (
    load_unified_dataset,
    validate_scene_anchors,
)


DISTANCE_TOLERANCE_A = 0.004

COORDINATE_TOLERANCE_A = 0.002


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def as_xyz(value):

    xyz = np.asarray(
        value,
        dtype=np.float64,
    )

    require(
        xyz.shape == (3,),
        "Expected three Cartesian coordinates",
    )

    require(
        np.isfinite(xyz).all(),
        "Non-finite Cartesian coordinates",
    )

    return xyz


def distance_A(a, b):

    return float(
        np.linalg.norm(
            as_xyz(a) - as_xyz(b)
        )
    )


def midpoint(a, b):

    return (
        as_xyz(a) + as_xyz(b)
    ) / 2.0


def angle_deg(a, vertex, c):

    a = as_xyz(a)
    vertex = as_xyz(vertex)
    c = as_xyz(c)

    u = a - vertex
    v = c - vertex

    denominator = (
        np.linalg.norm(u)
        * np.linalg.norm(v)
    )

    require(
        denominator > 1e-12,
        "Undefined angle: coincident points",
    )

    cosine = np.clip(
        np.dot(u, v) / denominator,
        -1.0,
        1.0,
    )

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


def unit_direction(start, end):

    delta = (
        as_xyz(end)
        - as_xyz(start)
    )

    length = np.linalg.norm(delta)

    require(
        length > 1e-12,
        "Zero-length interaction vector",
    )

    return delta / length


def build_spatial_record(
    record,
    mapping,
    mol,
    ligand_xyz,
    protein_atoms,
):

    ligand_index = int(
        mapping["ligand_index"]
    )

    protein_index = int(
        mapping["protein_index"]
    )

    require(
        0 <= ligand_index < mol.GetNumAtoms(),
        "Invalid ligand atom index",
    )

    require(
        0 <= protein_index < len(protein_atoms),
        "Invalid protein atom index",
    )

    ligand_atom = mol.GetAtomWithIdx(
        ligand_index
    )

    protein_atom = protein_atoms[
        protein_index
    ]

    ligand_position = as_xyz(
        ligand_xyz[ligand_index]
    )

    protein_position = as_xyz(
        protein_atom.xyz
    )

    measured_distance = distance_A(
        ligand_position,
        protein_position,
    )

    source_distance = float(
        record["distance_A"]
    )

    require(
        np.isfinite(source_distance),
        "Non-finite source distance",
    )

    error = abs(
        measured_distance
        - source_distance
    )

    require(
        error <= DISTANCE_TOLERANCE_A,
        (
            f"Distance mismatch: "
            f"{record['interaction_id']} "
            f"{error:.6f} A"
        ),
    )

    interaction_type = record[
        "interaction_type"
    ]

    source_angle = record.get(
        "DHA_angle_deg"
    )

    if source_angle is not None:

        source_angle = float(source_angle)

        require(
            np.isfinite(source_angle)
            and 0.0 <= source_angle <= 180.0,
            "Invalid source D-H-A angle",
        )

    overlap = record.get("overlap_A")

    if overlap is not None:

        overlap = float(overlap)

        require(
            np.isfinite(overlap),
            "Non-finite overlap magnitude",
        )

    donor_side = None
    acceptor_side = None

    if interaction_type == "HBAcceptor":

        donor_side = "protein"
        acceptor_side = "ligand"

    elif interaction_type == "HBDonor":

        donor_side = "ligand"
        acceptor_side = "protein"

    return {
        "interaction_id": record[
            "interaction_id"
        ],
        "interaction_type": interaction_type,
        "ligand_index": ligand_index,
        "ligand_element": (
            ligand_atom.GetSymbol()
        ),
        "protein_index": protein_index,
        "protein_atom": protein_atom.name,
        "protein_element": protein_atom.element,
        "protein_residue": protein_atom.label,
        "residue_key": list(
            protein_atom.residue_key
        ),
        "ligand_xyz": ligand_position.tolist(),
        "protein_xyz": protein_position.tolist(),
        "midpoint_xyz": midpoint(
            ligand_position,
            protein_position,
        ).tolist(),
        "ligand_to_protein_unit_vector": (
            unit_direction(
                ligand_position,
                protein_position,
            ).tolist()
        ),
        "source_distance_A": source_distance,
        "distance_A": measured_distance,
        "distance_error_A": error,
        "overlap_A": overlap,
        "severity": record.get("severity"),
        "donor_side": donor_side,
        "acceptor_side": acceptor_side,
        "source_DHA_angle_deg": source_angle,
        "hydrogen_xyz": None,
        "hydrogen_geometry_verified": False,
        "chemical_status": "CANDIDATE",
    }


def build_spatial_circuit(
    root,
    identifier,
    mode="combined",
):

    root = Path(root).resolve()

    stem, protein_path, ligand_path = (
        resolve_complex(
            root,
            identifier,
        )
    )

    protein_atoms = load_protein_atoms(
        protein_path
    )

    mol, ligand_xyz = load_ligand(
        ligand_path
    )

    ligand_xyz = np.asarray(
        ligand_xyz,
        dtype=np.float64,
    )

    original_xyz = ligand_xyz.copy()

    original_conformer = (
        mol.GetConformer()
        .GetPositions()
        .copy()
    )

    require(
        ligand_xyz.shape
        == (mol.GetNumAtoms(), 3),
        "Invalid ligand coordinate dimensions",
    )

    require(
        np.isfinite(ligand_xyz).all(),
        "Non-finite ligand coordinates",
    )

    require(
        np.allclose(
            ligand_xyz,
            original_conformer,
            atol=1e-8,
            rtol=0.0,
        ),
        "Ligand conformer coordinate mismatch",
    )

    protein_xyz = atom_coordinates(
        protein_atoms
    )

    require(
        np.isfinite(protein_xyz).all(),
        "Non-finite protein coordinates",
    )

    dataset, source_report = (
        load_unified_dataset(
            root,
            stem,
        )
    )

    records, mappings, anchor_report = (
        validate_scene_anchors(
            dataset,
            mol,
            protein_atoms,
            mode=mode,
            tolerance_A=COORDINATE_TOLERANCE_A,
        )
    )

    mapping_by_id = {
        mapping["interaction_id"]: mapping
        for mapping in mappings
    }

    require(
        len(mapping_by_id) == len(mappings),
        "Duplicate interaction mappings",
    )

    record_ids = [
        record["interaction_id"]
        for record in records
    ]

    require(
        len(record_ids) == len(set(record_ids)),
        "Duplicate source interaction IDs",
    )

    require(
        set(record_ids) == set(mapping_by_id),
        "Interaction mapping set mismatch",
    )

    spatial_records = []

    for record in records:

        mapping = mapping_by_id[
            record["interaction_id"]
        ]

        spatial_records.append(
            build_spatial_record(
                record,
                mapping,
                mol,
                ligand_xyz,
                protein_atoms,
            )
        )

    residue_keys = sorted({
        tuple(row["residue_key"])
        for row in spatial_records
    })

    interaction_counts = dict(
        Counter(
            row["interaction_type"]
            for row in spatial_records
        )
    )

    hydrogen_candidates = [
        row
        for row in spatial_records
        if row["interaction_type"] in {
            "HBAcceptor",
            "HBDonor",
        }
    ]

    require(
        np.array_equal(
            ligand_xyz,
            original_xyz,
        ),
        "Original ligand coordinates changed",
    )

    require(
        np.array_equal(
            mol.GetConformer().GetPositions(),
            original_conformer,
        ),
        "Original ligand conformer changed",
    )

    report = {
        "status": "PASS_MIC_V3_3D_BACKEND",
        "identifier": identifier,
        "complex": stem,
        "interaction_mode": mode,
        "protein_path": str(protein_path),
        "ligand_path": str(ligand_path),
        "coordinate_source": (
            "Original normalized docked 3D pose"
        ),
        "coordinate_units": "angstrom",
        "ligand_atoms": mol.GetNumAtoms(),
        "ligand_bonds": mol.GetNumBonds(),
        "protein_heavy_atoms": len(protein_atoms),
        "interaction_records": len(spatial_records),
        "interaction_counts": interaction_counts,
        "interacting_residue_count": len(
            residue_keys
        ),
        "interacting_residue_keys": [
            list(key)
            for key in residue_keys
        ],
        "unique_ligand_anchors": len({
            row["ligand_index"]
            for row in spatial_records
        }),
        "unique_protein_anchors": len({
            row["protein_index"]
            for row in spatial_records
        }),
        "maximum_distance_error_A": max(
            (
                row["distance_error_A"]
                for row in spatial_records
            ),
            default=0.0,
        ),
        "original_ligand_displacement_A": 0.0,
        "hydrogen_bond_candidates": len(
            hydrogen_candidates
        ),
        "verified_hydrogen_geometries": 0,
        "source_validation": source_report,
        "anchor_validation": anchor_report,
        "interactions": spatial_records,
        "protonation_validated": False,
        "topology_independently_validated": False,
        "visual_acceptance": False,
        "publication_ready": False,
    }

    scene = {
        "mol": mol,
        "ligand_xyz": ligand_xyz,
        "protein_atoms": protein_atoms,
        "protein_xyz": protein_xyz,
        "protein_path": protein_path,
        "ligand_path": ligand_path,
        "dataset": dataset,
        "records": records,
        "mappings": mappings,
        "spatial_records": spatial_records,
    }

    return scene, report
