
"""
Independent regression tests for MolArch MIC V3.

Run:
    python -m pytest tests/test_mic_v3.py -v
"""

from pathlib import Path
from collections import Counter

import numpy as np
import pytest

from rdkit import Chem
from rdkit.Chem import AllChem

from molarch.visualization.circuit import (
    build_circuit,
    identify_functional_groups,
    create_2d_molecule,
    molecular_signature,
)

from renderers.v3.mic_v3_2d import (
    draw_ligand,
    assign_card_positions,
    validate_card_layout,
    build_figure,
)

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def circuit():

    return build_circuit(
        ROOT,
        "1AAP",
        mode="combined",
    )


@pytest.fixture(scope="module")
def report(circuit):

    return circuit[1]


@pytest.fixture(scope="module")
def depiction(circuit):

    return circuit[0]


def group_names(smiles):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None

    return {
        row["name"]
        for row in identify_functional_groups(mol)
    }


# --------------------------------------------------
# Functional group classification
# --------------------------------------------------

def test_ester_detected():

    assert "Ester" in group_names("CC(=O)OC")


def test_ester_not_ether():

    assert "Ether" not in group_names("CC(=O)OC")


def test_ester_carbonyl_detected():

    assert "Carbonyl" in group_names("CC(=O)OC")


def test_ordinary_ether_detected():

    assert "Ether" in group_names("COC")


def test_ether_not_ester():

    assert "Ester" not in group_names("COC")


def test_alcohol_detected():

    assert "Hydroxyl" in group_names("CCO")


def test_carboxylic_acid_detected():

    assert "Carboxylic acid" in group_names("CC(=O)O")


def test_acid_not_alcohol():

    assert "Hydroxyl" not in group_names("CC(=O)O")


def test_alkene_detected():

    assert "Alkene" in group_names("CC=CC")


def test_saturated_hydrocarbon():

    assert group_names("CCCC") == set()


# --------------------------------------------------
# Molecular coordinate preservation
# --------------------------------------------------

def test_independent_coordinate_preservation():

    mol = Chem.AddHs(
        Chem.MolFromSmiles("C[C@H](O)CC")
    )

    result = AllChem.EmbedMolecule(
        mol,
        randomSeed=42,
    )

    assert result == 0

    mol = Chem.RemoveHs(mol)

    before = mol.GetConformer().GetPositions().copy()

    signature = molecular_signature(mol)

    depiction, validation = create_2d_molecule(mol)

    after = mol.GetConformer().GetPositions()

    assert np.array_equal(before, after)

    assert molecular_signature(depiction) == signature

    assert validation[
        "maximum_original_displacement_A"
    ] == 0.0


def test_backend_status(report):

    assert report["status"] == "PASS_MIC_V3_BACKEND"


def test_source_hash_count(report):

    assert report["source_validation"][
        "verified_source_count"
    ] == 9


def test_ligand_atom_count(report):

    assert report["ligand_atoms"] == 33


def test_ligand_bond_count(report):

    assert report["ligand_bonds"] == 36


def test_molecular_formula(report):

    assert report["depiction"]["signature"][
        "formula"
    ] == "C31H52O2"


def test_original_displacement(report):

    assert report["depiction"][
        "maximum_original_displacement_A"
    ] == 0.0


def test_stereochemistry_preserved(report):

    assert report["depiction"][
        "stereochemistry_preserved"
    ] is True


def test_planar_depiction(depiction):

    xyz = depiction.GetConformer().GetPositions()

    assert np.max(np.abs(xyz[:, 2])) <= 1e-8


def test_finite_depiction(depiction):

    xyz = depiction.GetConformer().GetPositions()

    assert np.isfinite(xyz).all()


def test_correct_ligand_functional_groups(report):

    counts = Counter(
        row["name"]
        for row in report["functional_groups"]
    )

    assert counts == {
        "Ester": 1,
        "Carbonyl": 1,
        "Alkene": 1,
    }


# --------------------------------------------------
# Interaction identity and geometry
# --------------------------------------------------

def test_interaction_count(report):

    assert report["interaction_count"] == 6


def test_interaction_distribution(report):

    assert report["interaction_counts"] == {
        "geometric_overlap": 2,
        "HBAcceptor": 1,
        "Hydrophobic": 3,
    }


def test_unique_interaction_ids(report):

    ids = [
        row["interaction_id"]
        for row in report["interactions"]
    ]

    assert len(ids) == len(set(ids))


def test_residue_count(report):

    assert len(report["interacting_residues"]) == 3


def test_expected_residues(report):

    assert set(report["interacting_residues"]) == {
        "GLU3.A",
        "GLU7.A",
        "ARG42.A",
    }


def test_interaction_indices(report):

    for row in report["interactions"]:

        assert (
            0 <= row["ligand_index"]
            < report["ligand_atoms"]
        )


def test_ligand_element_identity(
    report,
    depiction,
):

    for row in report["interactions"]:

        atom = depiction.GetAtomWithIdx(
            row["ligand_index"]
        )

        assert atom.GetSymbol() == row["ligand_element"]


def test_recomputed_distances(report):

    for row in report["interactions"]:

        a = np.asarray(row["ligand_xyz"])

        b = np.asarray(row["protein_xyz"])

        measured = np.linalg.norm(a - b)

        assert abs(
            measured - row["distance_A"]
        ) <= 0.002


def test_hydrogen_bond_anchor(report):

    rows = [
        row for row in report["interactions"]
        if row["interaction_type"] == "HBAcceptor"
    ]

    assert len(rows) == 1

    row = rows[0]

    assert row["ligand_element"] == "O"

    assert row["protein_residue"] == "ARG42.A"

    assert row["protein_atom"] == "NH2"

    assert row["ligand_index"] == 1

    assert 0 < row["DHA_angle_deg"] <= 180


def test_geometric_warnings_preserved(report):

    warnings = [
        row for row in report["interactions"]
        if row["interaction_type"] == "geometric_overlap"
    ]

    assert len(warnings) == 2

    assert all(
        row["overlap_A"] > 0
        for row in warnings
    )


def test_shared_steric_anchor(report):

    warnings = [
        row for row in report["interactions"]
        if row["interaction_type"] == "geometric_overlap"
    ]

    assert {
        row["ligand_index"]
        for row in warnings
    } == {10}


def test_scientific_limitations(report):

    assert report["publication_ready"] is False

    assert report["protonation_validated"] is False

    assert report[
        "topology_independently_validated"
    ] is False


# --------------------------------------------------
# Drawing anchors and layout
# --------------------------------------------------

@pytest.fixture(scope="module")
def drawing(depiction):

    return draw_ligand(
        depiction,
        width=1200,
        height=800,
    )


def test_drawing_dimensions(drawing):

    pixels, _ = drawing

    assert pixels.shape == (800, 1200, 3)


def test_drawing_anchor_count(drawing):

    _, anchors = drawing

    assert len(anchors) == 33


def test_drawing_anchor_bounds(drawing):

    _, anchors = drawing

    for x, y in anchors.values():

        assert 0 <= x <= 1200

        assert 0 <= y <= 800


def test_drawing_not_blank(drawing):

    pixels, _ = drawing

    assert np.std(pixels) > 0


def test_card_count(report, drawing):

    _, anchors = drawing

    cards = assign_card_positions(
        report["interactions"],
        anchors,
        1200,
    )

    assert len(cards) == 6


def test_card_layout(report, drawing):

    _, anchors = drawing

    cards = assign_card_positions(
        report["interactions"],
        anchors,
        1200,
    )

    assert validate_card_layout(cards) is True


def test_collision_rejected():

    card = {
        "x": 0.1,
        "y": 0.1,
        "width": 0.2,
        "height": 0.2,
    }

    with pytest.raises(RuntimeError):

        validate_card_layout([
            card.copy(),
            card.copy(),
        ])


def test_out_of_bounds_card_rejected():

    card = {
        "x": 0.95,
        "y": 0.1,
        "width": 0.2,
        "height": 0.2,
    }

    with pytest.raises(RuntimeError):

        validate_card_layout([card])


def test_empty_card_layout():

    assert validate_card_layout([]) is True


def test_complete_rendering(depiction, report):

    fig, layout = build_figure(
        depiction,
        report,
    )

    try:

        fig.canvas.draw()

        assert layout["status"] == "PASS_MIC_V3_LAYOUT"

        assert layout["rendered_connections"] == 6

        assert layout["interaction_cards"] == 6

        expected = {
            row["interaction_id"]: row["ligand_index"]
            for row in report["interactions"]
        }

        observed = {
            row["interaction_id"]: row["ligand_index"]
            for row in layout["connections"]
        }

        assert observed == expected

    finally:

        plt.close(fig)
