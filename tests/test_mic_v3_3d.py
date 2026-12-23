
"""
MolArch MIC V3 3D backend tests.
"""

from pathlib import Path

import numpy as np
import pytest

from molarch.visualization.circuit_3d import (
    as_xyz,
    distance_A,
    midpoint,
    angle_deg,
    unit_direction,
    build_spatial_circuit,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def backend():

    return build_spatial_circuit(
        ROOT,
        "1AAP",
        mode="combined",
    )


def test_valid_coordinates():

    assert np.array_equal(
        as_xyz([1, 2, 3]),
        [1, 2, 3],
    )


def test_invalid_dimensions():

    with pytest.raises(RuntimeError):

        as_xyz([1, 2])


def test_nonfinite_coordinates():

    with pytest.raises(RuntimeError):

        as_xyz([1, np.nan, 3])


def test_distance():

    assert distance_A(
        [0, 0, 0],
        [3, 4, 0],
    ) == pytest.approx(5.0)


def test_midpoint():

    assert np.allclose(
        midpoint(
            [0, 0, 0],
            [2, 4, 6],
        ),
        [1, 2, 3],
    )


def test_right_angle():

    assert angle_deg(
        [1, 0, 0],
        [0, 0, 0],
        [0, 1, 0],
    ) == pytest.approx(90.0)


def test_linear_angle():

    assert angle_deg(
        [-1, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
    ) == pytest.approx(180.0)


def test_degenerate_angle():

    with pytest.raises(RuntimeError):

        angle_deg(
            [0, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
        )


def test_unit_vector():

    vector = unit_direction(
        [0, 0, 0],
        [3, 4, 0],
    )

    assert np.allclose(
        vector,
        [0.6, 0.8, 0],
    )


def test_zero_length_vector():

    with pytest.raises(RuntimeError):

        unit_direction(
            [0, 0, 0],
            [0, 0, 0],
        )


def test_backend_status(backend):

    assert backend[1]["status"] == (
        "PASS_MIC_V3_3D_BACKEND"
    )


def test_ligand_atoms(backend):

    assert backend[1]["ligand_atoms"] == 33


def test_ligand_bonds(backend):

    assert backend[1]["ligand_bonds"] == 36


def test_protein_heavy_atoms(backend):

    assert backend[1][
        "protein_heavy_atoms"
    ] == 433


def test_interaction_count(backend):

    assert backend[1][
        "interaction_records"
    ] == 6


def test_interaction_distribution(backend):

    assert backend[1]["interaction_counts"] == {
        "geometric_overlap": 2,
        "HBAcceptor": 1,
        "Hydrophobic": 3,
    }


def test_residue_count(backend):

    assert backend[1][
        "interacting_residue_count"
    ] == 3


def test_unique_ligand_anchors(backend):

    assert backend[1][
        "unique_ligand_anchors"
    ] == 5


def test_unique_protein_anchors(backend):

    assert backend[1][
        "unique_protein_anchors"
    ] == 5


def test_unique_interaction_ids(backend):

    rows = backend[1]["interactions"]

    ids = [
        row["interaction_id"]
        for row in rows
    ]

    assert len(ids) == len(set(ids))


def test_original_coordinates(backend):

    scene, report = backend

    assert np.array_equal(
        scene["ligand_xyz"],
        scene["mol"]
        .GetConformer()
        .GetPositions(),
    )

    assert report[
        "original_ligand_displacement_A"
    ] == 0.0


def test_original_ligand_is_3d(backend):

    scene, _ = backend

    centered = (
        scene["ligand_xyz"]
        - scene["ligand_xyz"].mean(axis=0)
    )

    assert np.linalg.matrix_rank(
        centered
    ) == 3


def test_ligand_anchor_identity(backend):

    scene, report = backend

    for row in report["interactions"]:

        expected = scene["ligand_xyz"][
            row["ligand_index"]
        ]

        assert np.allclose(
            expected,
            row["ligand_xyz"],
        )


def test_protein_anchor_identity(backend):

    scene, report = backend

    for row in report["interactions"]:

        atom = scene["protein_atoms"][
            row["protein_index"]
        ]

        assert atom.name == row["protein_atom"]

        assert np.allclose(
            atom.xyz,
            row["protein_xyz"],
        )


def test_recomputed_distances(backend):

    for row in backend[1]["interactions"]:

        actual = distance_A(
            row["ligand_xyz"],
            row["protein_xyz"],
        )

        assert actual == pytest.approx(
            row["distance_A"],
            abs=1e-8,
        )


def test_source_distance_error(backend):

    assert backend[1][
        "maximum_distance_error_A"
    ] <= 0.004


def test_interaction_midpoints(backend):

    for row in backend[1]["interactions"]:

        expected = midpoint(
            row["ligand_xyz"],
            row["protein_xyz"],
        )

        assert np.allclose(
            expected,
            row["midpoint_xyz"],
        )


def test_normalized_directions(backend):

    for row in backend[1]["interactions"]:

        vector = row[
            "ligand_to_protein_unit_vector"
        ]

        assert np.linalg.norm(
            vector
        ) == pytest.approx(1.0)


def test_hydrogen_bond_identity(backend):

    rows = [
        row
        for row in backend[1]["interactions"]
        if row["interaction_type"]
        == "HBAcceptor"
    ]

    assert len(rows) == 1

    row = rows[0]

    assert row["ligand_index"] == 1
    assert row["ligand_element"] == "O"
    assert row["protein_residue"] == "ARG42.A"
    assert row["protein_atom"] == "NH2"
    assert row["donor_side"] == "protein"
    assert row["acceptor_side"] == "ligand"


def test_hydrogen_bond_distance(backend):

    rows = [
        row
        for row in backend[1]["interactions"]
        if row["interaction_type"]
        == "HBAcceptor"
    ]

    assert rows[0]["distance_A"] == (
        pytest.approx(
            3.3096,
            abs=0.004,
        )
    )


def test_shared_overlap_anchor(backend):

    rows = [
        row
        for row in backend[1]["interactions"]
        if row["interaction_type"]
        == "geometric_overlap"
    ]

    assert len(rows) == 2

    assert {
        row["ligand_index"]
        for row in rows
    } == {10}

    assert {
        row["protein_atom"]
        for row in rows
    } == {"CD", "OE1"}


def test_overlap_values_preserved(backend):

    rows = [
        row
        for row in backend[1]["interactions"]
        if row["interaction_type"]
        == "geometric_overlap"
    ]

    values = sorted(
        row["overlap_A"]
        for row in rows
    )

    assert values == pytest.approx(
        [0.52829348, 0.71961458],
        abs=0.004,
    )


def test_no_fabricated_hydrogen(backend):

    for row in backend[1]["interactions"]:

        assert row["hydrogen_xyz"] is None

        assert row[
            "hydrogen_geometry_verified"
        ] is False


def test_scientific_limitations(backend):

    report = backend[1]

    assert report[
        "protonation_validated"
    ] is False

    assert report[
        "topology_independently_validated"
    ] is False

    assert report[
        "publication_ready"
    ] is False
