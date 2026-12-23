
"""
MolArch MIC V3 explicit hydrogen geometry.

Recomputes geometry using prepared molecular
coordinates and verifies source atom identities.

No coordinate optimization or hydrogen generation.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np

from rdkit import Chem

from molarch.visualization.circuit_3d import (
    require,
    as_xyz,
    distance_A,
    angle_deg,
)


DISTANCE_TOLERANCE_A = 0.004
ANGLE_TOLERANCE_DEG = 0.5
ANCHOR_TOLERANCE_A = 0.002


def load_prepared_molecule(path):

    path = Path(path)

    require(
        path.is_file(),
        f"Prepared molecule missing: {path}",
    )

    if path.suffix.lower() == ".rdkit":

        mol = Chem.Mol(
            path.read_bytes()
        )

    elif path.suffix.lower() == ".sdf":

        supplier = Chem.SDMolSupplier(
            str(path),
            removeHs=False,
            sanitize=True,
        )

        molecules = [
            mol for mol in supplier
            if mol is not None
        ]

        require(
            len(molecules) == 1,
            "Expected one prepared molecule",
        )

        mol = molecules[0]

    else:

        raise RuntimeError(
            f"Unsupported format: {path}"
        )

    require(
        mol is not None,
        "Prepared molecule loading failed",
    )

    require(
        mol.GetNumConformers() == 1,
        "Expected exactly one conformer",
    )

    xyz = mol.GetConformer().GetPositions()

    require(
        np.isfinite(xyz).all(),
        "Non-finite prepared coordinates",
    )

    return mol


def atom_position(mol, index):

    index = int(index)

    require(
        0 <= index < mol.GetNumAtoms(),
        f"Invalid prepared atom index: {index}",
    )

    return as_xyz(
        mol.GetConformer().GetPositions()[index]
    )


def validate_protein_identity(atom, metadata):

    info = atom.GetPDBResidueInfo()

    require(
        info is not None,
        "Protein atom lacks PDB identity",
    )

    checks = {
        "atom_name": info.GetName().strip(),
        "serial": info.GetSerialNumber(),
        "residue_name": (
            info.GetResidueName().strip()
        ),
        "residue_number": info.GetResidueNumber(),
        "chain": info.GetChainId().strip(),
        "insertion_code": (
            info.GetInsertionCode().strip()
        ),
    }

    for key, actual in checks.items():

        if key in metadata:

            expected = metadata[key]

            require(
                actual == expected,
                (
                    f"Protein identity mismatch "
                    f"{key}: {actual} != {expected}"
                ),
            )

    return checks


def recompute_hydrogen_geometry(
    donor,
    hydrogen,
    acceptor,
):

    return {
        "donor_acceptor_distance_A": distance_A(
            donor, acceptor
        ),
        "donor_hydrogen_distance_A": distance_A(
            donor, hydrogen
        ),
        "hydrogen_acceptor_distance_A": distance_A(
            hydrogen, acceptor
        ),
        "DHA_angle_deg": angle_deg(
            donor, hydrogen, acceptor
        ),
    }


def verify_hydrogen_record(
    source,
    spatial,
    prepared_protein,
    prepared_ligand,
):

    verified = source["source_verified_record"]
    geometry = verified["geometry"]

    interaction_type = source["interaction_type"]

    require(
        interaction_type in {
            "HBAcceptor",
            "HBDonor",
        },
        "Not a hydrogen-bond record",
    )

    ligand_index = int(
        geometry["ligand_anchor_index"]
    )

    protein_index = int(
        geometry["protein_anchor_index"]
    )

    hydrogen_index = int(
        geometry["hydrogen_index"]
    )

    ligand_xyz = atom_position(
        prepared_ligand,
        ligand_index,
    )

    protein_xyz = atom_position(
        prepared_protein,
        protein_index,
    )

    require(
        distance_A(
            ligand_xyz,
            spatial["ligand_xyz"],
        ) <= ANCHOR_TOLERANCE_A,
        "Prepared ligand anchor mismatch",
    )

    require(
        distance_A(
            protein_xyz,
            spatial["protein_xyz"],
        ) <= ANCHOR_TOLERANCE_A,
        "Prepared protein anchor mismatch",
    )

    ligand_atom = prepared_ligand.GetAtomWithIdx(
        ligand_index
    )

    protein_atom = prepared_protein.GetAtomWithIdx(
        protein_index
    )

    require(
        ligand_atom.GetSymbol()
        == spatial["ligand_element"],
        "Ligand element mismatch",
    )

    require(
        protein_atom.GetSymbol()
        == spatial["protein_element"],
        "Protein element mismatch",
    )

    validate_protein_identity(
        protein_atom,
        verified["protein_anchor"],
    )

    if interaction_type == "HBAcceptor":

        donor_mol = prepared_protein
        donor_index = protein_index

        donor_xyz = protein_xyz
        acceptor_xyz = ligand_xyz

        hydrogen_metadata = [
            atom
            for atom in verified["protein_atoms"]
            if int(atom["index"]) == hydrogen_index
        ]

        hydrogen_side = "protein"

    else:

        donor_mol = prepared_ligand
        donor_index = ligand_index

        donor_xyz = ligand_xyz
        acceptor_xyz = protein_xyz

        hydrogen_metadata = [
            atom
            for atom in verified["ligand_atoms"]
            if int(atom["index"]) == hydrogen_index
        ]

        hydrogen_side = "ligand"

    hydrogen_xyz = atom_position(
        donor_mol,
        hydrogen_index,
    )

    hydrogen_atom = donor_mol.GetAtomWithIdx(
        hydrogen_index
    )

    require(
        hydrogen_atom.GetAtomicNum() == 1,
        "Mapped hydrogen is not hydrogen",
    )

    require(
        len(hydrogen_metadata) == 1,
        "Hydrogen source identity is ambiguous",
    )

    require(
        hydrogen_metadata[0]["element"] == "H",
        "Source hydrogen element mismatch",
    )

    if hydrogen_side == "protein":

        validate_protein_identity(
            hydrogen_atom,
            hydrogen_metadata[0],
        )

    bond = donor_mol.GetBondBetweenAtoms(
        donor_index,
        hydrogen_index,
    )

    require(
        bond is not None,
        "Donor-hydrogen bond missing",
    )

    require(
        hydrogen_atom.GetDegree() == 1,
        "Unexpected hydrogen connectivity",
    )

    require(
        distance_A(
            hydrogen_xyz,
            verified["hydrogen_xyz"],
        ) <= ANCHOR_TOLERANCE_A,
        "Hydrogen source coordinate mismatch",
    )

    measured = recompute_hydrogen_geometry(
        donor_xyz,
        hydrogen_xyz,
        acceptor_xyz,
    )

    expected = {
        "donor_acceptor_distance_A": float(
            geometry["distance_A"]
        ),
        "donor_hydrogen_distance_A": float(
            geometry["donor_hydrogen_distance_A"]
        ),
        "hydrogen_acceptor_distance_A": float(
            geometry["hydrogen_acceptor_distance_A"]
        ),
        "DHA_angle_deg": float(
            geometry["DHA_angle_deg"]
        ),
    }

    errors = {}

    for key, expected_value in expected.items():

        require(
            np.isfinite(expected_value),
            f"Non-finite source value: {key}",
        )

        error = abs(
            measured[key] - expected_value
        )

        tolerance = (
            ANGLE_TOLERANCE_DEG
            if key == "DHA_angle_deg"
            else DISTANCE_TOLERANCE_A
        )

        require(
            error <= tolerance,
            f"Geometry mismatch {key}: {error}",
        )

        errors[key] = error

    result = deepcopy(spatial)

    result.update({
        "hydrogen_index": hydrogen_index,
        "hydrogen_side": hydrogen_side,
        "hydrogen_name": (
            hydrogen_metadata[0].get(
                "atom_name",
                f"H[{hydrogen_index}]",
            )
        ),
        "hydrogen_xyz": hydrogen_xyz.tolist(),
        "donor_xyz": donor_xyz.tolist(),
        "acceptor_xyz": acceptor_xyz.tolist(),
        "hydrogen_geometry": measured,
        "hydrogen_geometry_errors": errors,
        "hydrogen_geometry_verified": True,
        "prepared_donor_hydrogen_bond_verified": True,
        "geometry_status": (
            "PASS_EXPLICIT_HYDROGEN_GEOMETRY"
        ),
        "chemical_status": "CANDIDATE",
    })

    return result


def enrich_spatial_geometry(scene, report):

    sources = scene["dataset"]["sources"]

    prepared_protein = load_prepared_molecule(
        sources["prepared_protein"]["path"]
    )

    prepared_ligand = load_prepared_molecule(
        sources["prepared_ligand"]["path"]
    )

    source_by_id = {
        record["interaction_id"]: record
        for record in scene["records"]
    }

    enriched = []

    for spatial in scene["spatial_records"]:

        if spatial["interaction_type"] in {
            "HBAcceptor",
            "HBDonor",
        }:

            enriched.append(
                verify_hydrogen_record(
                    source_by_id[
                        spatial["interaction_id"]
                    ],
                    spatial,
                    prepared_protein,
                    prepared_ligand,
                )
            )

        else:

            enriched.append(
                deepcopy(spatial)
            )

    verified_count = sum(
        bool(row["hydrogen_geometry_verified"])
        for row in enriched
    )

    require(
        verified_count
        == report["hydrogen_bond_candidates"],
        "Hydrogen geometry verification incomplete",
    )

    result = deepcopy(report)

    result.update({
        "status": "PASS_MIC_V3_EXPLICIT_GEOMETRY",
        "verified_hydrogen_geometries": verified_count,
        "interactions": enriched,
        "protonation_validated": False,
        "topology_independently_validated": False,
        "publication_ready": False,
    })

    return enriched, result
