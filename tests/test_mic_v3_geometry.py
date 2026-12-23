
from pathlib import Path

import numpy as np
import pytest

from molarch.visualization.circuit_3d import (
    build_spatial_circuit,
)

from molarch.visualization.circuit_geometry import (
    enrich_spatial_geometry,
    recompute_hydrogen_geometry,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def geometry_backend():

    scene, report = build_spatial_circuit(
        ROOT,
        "1AAP",
        mode="combined",
    )

    original = scene["ligand_xyz"].copy()

    rows, result = enrich_spatial_geometry(
        scene,
        report,
    )

    return scene, rows, result, original


@pytest.fixture(scope="module")
def hydrogen(geometry_backend):

    return next(
        row
        for row in geometry_backend[1]
        if row["interaction_id"] == "INT_00045"
    )


def test_linear_geometry():

    result = recompute_hydrogen_geometry(
        [0, 0, 0],
        [1, 0, 0],
        [3, 0, 0],
    )

    assert result["DHA_angle_deg"] == 180.0

    assert result[
        "donor_acceptor_distance_A"
    ] == 3.0


def test_geometry_status(geometry_backend):

    assert geometry_backend[2]["status"] == (
        "PASS_MIC_V3_EXPLICIT_GEOMETRY"
    )


def test_record_preservation(geometry_backend):

    assert len(geometry_backend[1]) == 6


def test_verified_hydrogen_count(geometry_backend):

    assert geometry_backend[2][
        "verified_hydrogen_geometries"
    ] == 1


def test_hydrogen_index(hydrogen):

    assert hydrogen["hydrogen_index"] == 400


def test_hydrogen_name(hydrogen):

    assert hydrogen["hydrogen_name"] == "2HH2"


def test_hydrogen_side(hydrogen):

    assert hydrogen["hydrogen_side"] == "protein"


def test_hydrogen_coordinates(hydrogen):

    assert np.allclose(
        hydrogen["hydrogen_xyz"],
        [27.160, 24.521, 47.349],
        atol=0.002,
        rtol=0,
    )


def test_donor_hydrogen_bond(hydrogen):

    assert hydrogen[
        "prepared_donor_hydrogen_bond_verified"
    ] is True


def test_donor_acceptor_distance(hydrogen):

    assert hydrogen["hydrogen_geometry"][
        "donor_acceptor_distance_A"
    ] == pytest.approx(
        3.309591,
        abs=0.004,
    )


def test_donor_hydrogen_distance(hydrogen):

    assert hydrogen["hydrogen_geometry"][
        "donor_hydrogen_distance_A"
    ] == pytest.approx(
        1.020497,
        abs=0.004,
    )


def test_hydrogen_acceptor_distance(hydrogen):

    assert hydrogen["hydrogen_geometry"][
        "hydrogen_acceptor_distance_A"
    ] == pytest.approx(
        2.305577,
        abs=0.004,
    )


def test_hydrogen_angle(hydrogen):

    assert hydrogen["hydrogen_geometry"][
        "DHA_angle_deg"
    ] == pytest.approx(
        167.622508,
        abs=0.5,
    )


def test_original_coordinates(geometry_backend):

    scene, _, _, original = geometry_backend

    assert np.array_equal(
        scene["ligand_xyz"],
        original,
    )

    assert np.array_equal(
        scene["mol"].GetConformer().GetPositions(),
        original,
    )


def test_overlap_preservation(geometry_backend):

    rows = [
        row
        for row in geometry_backend[1]
        if row["interaction_type"]
        == "geometric_overlap"
    ]

    assert len(rows) == 2

    assert all(
        row["hydrogen_xyz"] is None
        for row in rows
    )


def test_scientific_limitations(geometry_backend):

    report = geometry_backend[2]

    assert report["protonation_validated"] is False

    assert report[
        "topology_independently_validated"
    ] is False

    assert report["publication_ready"] is False
