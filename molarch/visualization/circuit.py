
"""
MolArch MIC V3
Coordinate-preserving molecular interaction circuit backend.
"""

from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem import rdMolDescriptors

from molarch.visualization.structure import (
    resolve_complex,
    load_protein_atoms,
    load_ligand,
)

from molarch.visualization.integration import (
    load_unified_dataset,
    validate_scene_anchors,
)

from molarch.visualization.interaction_rendering import (
    record_style,
)


SCHEMA_VERSION = "1.0.0"

FUNCTIONAL_GROUPS = {
    "Ester": "[CX3](=[OX1])[OX2][#6]",
    "Carbonyl": "[CX3]=[OX1]",
    "Alkene": "[CX3]=[CX3]",
    "Hydroxyl": "[OX2H;!$(O-C=O)]",
    "Ether": "[OX2;H0;!$(O-C=O)]([#6])[#6]",
    "Carboxylic acid": "[CX3](=[OX1])[OX2H1]",
    "Amine": "[NX3;!$(N-C=O)]",
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def molecular_signature(mol):

    return {
        "atoms": mol.GetNumAtoms(),
        "bonds": mol.GetNumBonds(),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "canonical_isomeric_smiles": Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        ),
        "formal_charge": Chem.GetFormalCharge(mol),
        "atom_symbols": [
            atom.GetSymbol()
            for atom in mol.GetAtoms()
        ],
        "bond_topology": [
            [
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                str(bond.GetBondType()),
                str(bond.GetStereo()),
            ]
            for bond in mol.GetBonds()
        ],
    }


def identify_functional_groups(mol):

    groups = []

    for name, smarts in FUNCTIONAL_GROUPS.items():

        query = Chem.MolFromSmarts(smarts)

        require(
            query is not None,
            f"Invalid SMARTS: {name}",
        )

        matches = mol.GetSubstructMatches(
            query,
            uniquify=True,
        )

        for match in matches:

            groups.append({
                "name": name,
                "atom_indices": [
                    int(index) for index in match
                ],
                "smarts": smarts,
            })

    return groups


def create_2d_molecule(mol):

    original_xyz = np.asarray(
        mol.GetConformer().GetPositions(),
        dtype=float,
    ).copy()

    original_signature = molecular_signature(mol)

    depiction = Chem.Mol(mol)

    depiction.RemoveAllConformers()

    rdDepictor.Compute2DCoords(
        depiction,
        canonOrient=True,
        clearConfs=True,
    )

    coordinates = np.asarray(
        depiction.GetConformer().GetPositions(),
        dtype=float,
    )

    require(
        coordinates.shape == (
            mol.GetNumAtoms(), 3
        ),
        "Unexpected depiction coordinate shape",
    )

    require(
        np.isfinite(coordinates).all(),
        "Non-finite depiction coordinates",
    )

    require(
        np.max(np.abs(coordinates[:, 2])) <= 1e-8,
        "Depiction is not planar",
    )

    require(
        molecular_signature(depiction)
        == original_signature,
        "Molecular graph or stereochemistry changed",
    )

    current_xyz = np.asarray(
        mol.GetConformer().GetPositions(),
        dtype=float,
    )

    displacement = float(
        np.max(
            np.linalg.norm(
                current_xyz - original_xyz,
                axis=1,
            )
        )
    )

    require(
        displacement <= 1e-8,
        "Original molecular coordinates changed",
    )

    return depiction, {
        "status": "PASS_2D_DEPICTION",
        "original_coordinates_preserved": True,
        "maximum_original_displacement_A": displacement,
        "molecular_graph_preserved": True,
        "stereochemistry_preserved": True,
        "depiction_coordinates": coordinates.tolist(),
        "signature": original_signature,
    }


def interaction_name(record):

    kind = record["interaction_type"]

    if kind in {"HBAcceptor", "HBDonor"}:
        return "H-bond candidate"

    if kind == "Hydrophobic":
        return "Hydrophobic candidate"

    if kind == "geometric_overlap":

        if record.get("severity") == "large_overlap":
            return "Large overlap warning"

        return "Overlap warning"

    if kind == "VdWContact":
        return "Van der Waals contact"

    raise ValueError(
        f"Unsupported interaction: {kind}"
    )


def build_circuit(
    root,
    identifier,
    mode="combined",
):

    root = Path(root)

    require(
        mode in {
            "primary",
            "combined",
            "heavy",
            "steric",
        },
        f"Unsupported MIC mode: {mode}",
    )

    stem, protein_path, ligand_path = (
        resolve_complex(root, identifier)
    )

    protein_atoms = load_protein_atoms(
        protein_path
    )

    ligand, ligand_xyz = load_ligand(
        ligand_path
    )

    dataset, source_report = (
        load_unified_dataset(root, stem)
    )

    require(
        Path(
            dataset["sources"]
            ["normalized_ligand"]["path"]
        ).resolve() == ligand_path.resolve(),
        "Normalized ligand source mismatch",
    )

    require(
        Path(
            dataset["sources"]
            ["normalized_protein"]["path"]
        ).resolve() == protein_path.resolve(),
        "Normalized protein source mismatch",
    )

    records, mappings, anchor_report = (
        validate_scene_anchors(
            dataset,
            ligand,
            protein_atoms,
            mode=mode,
        )
    )

    mapping_by_id = {
        row["interaction_id"]: row
        for row in mappings
    }

    require(
        len(mapping_by_id) == len(records),
        "Duplicate or missing interaction mappings",
    )

    depiction, depiction_report = (
        create_2d_molecule(ligand)
    )

    groups = identify_functional_groups(ligand)

    interactions = []

    for number, record in enumerate(
        records,
        start=1,
    ):

        interaction_id = record["interaction_id"]

        mapping = mapping_by_id[interaction_id]

        ligand_index = mapping["ligand_index"]

        protein_atom = protein_atoms[
            mapping["protein_index"]
        ]

        source_protein = record["protein"]

        require(
            protein_atom.name
            == source_protein["atom_name"],
            f"Protein atom identity mismatch: {interaction_id}",
        )

        require(
            protein_atom.residue
            == source_protein["residue"]
            and protein_atom.chain
            == source_protein["chain"]
            and protein_atom.residue_number
            == source_protein["resid"]
            and protein_atom.insertion_code
            == source_protein["icode"],
            f"Protein residue identity mismatch: {interaction_id}",
        )

        original_ligand_xyz = np.asarray(
            record["ligand"]["xyz"],
            dtype=float,
        )

        original_protein_xyz = np.asarray(
            record["protein"]["xyz"],
            dtype=float,
        )

        measured = float(
            np.linalg.norm(
                original_ligand_xyz
                - original_protein_xyz
            )
        )

        reported = float(
            record["distance_A"]
        )

        require(
            abs(measured - reported) <= 0.002,
            f"Distance mismatch: {interaction_id}",
        )

        style = record_style(record)

        associated_groups = sorted({
            group["name"]
            for group in groups
            if ligand_index in group["atom_indices"]
        })

        interactions.append({
            "number": number,
            "interaction_id": interaction_id,
            "interaction_type": record[
                "interaction_type"
            ],
            "label": interaction_name(record),
            "ligand_index": ligand_index,
            "ligand_element": ligand.GetAtomWithIdx(
                ligand_index
            ).GetSymbol(),
            "protein_residue": record[
                "protein_residue"
            ],
            "protein_atom": protein_atom.name,
            "protein_element": protein_atom.element,
            "protein_serial": protein_atom.serial,
            "distance_A": measured,
            "distance_error_A": abs(
                measured - reported
            ),
            "DHA_angle_deg": record.get(
                "DHA_angle_deg"
            ),
            "overlap_A": record.get(
                "overlap_A"
            ),
            "severity": record.get(
                "severity"
            ),
            "color": style["color"],
            "functional_groups": associated_groups,
            "ligand_xyz": original_ligand_xyz.tolist(),
            "protein_xyz": original_protein_xyz.tolist(),
            "evidence_status": record[
                "evidence_status"
            ],
        })

    counts = dict(Counter(
        row["interaction_type"]
        for row in interactions
    ))

    require(
        len(interactions) == len(records),
        "Incomplete interaction circuit",
    )

    require(
        np.array_equal(
            ligand_xyz,
            ligand.GetConformer().GetPositions(),
        ),
        "Original ligand coordinates changed",
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS_MIC_V3_BACKEND",
        "complex": stem,
        "identifier": identifier,
        "interaction_mode": mode,
        "source_validation": source_report,
        "anchor_mapping": anchor_report,
        "depiction": depiction_report,
        "ligand_atoms": ligand.GetNumAtoms(),
        "ligand_bonds": ligand.GetNumBonds(),
        "functional_groups": groups,
        "interaction_count": len(interactions),
        "interaction_counts": counts,
        "interacting_residues": sorted({
            row["protein_residue"]
            for row in interactions
        }),
        "interactions": interactions,
        "distance_source": "Original 3D coordinates",
        "protonation_validated": False,
        "topology_independently_validated": False,
        "publication_ready": False,
        "scientific_limitations": [
            "Chemical interactions are computational candidates.",
            "2D distances are not molecular distances.",
            "Hydrogen-bond angles are inherited.",
            "Geometric overlap is not an energy calculation.",
            "Functional group matches can overlap.",
            "Connections do not represent electron flow.",
        ],
    }

    return depiction, report
