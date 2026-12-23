
from pathlib import Path

import numpy as np
import pytest

from molarch.visualization.circuit_3d import (
    build_spatial_circuit,
)

from molarch.visualization.circuit_geometry import (
    enrich_spatial_geometry,
)

from molarch.visualization.geometry_inset import (
    reconstruct_geometry,
)

from molarch.visualization.spatial_labels import (
    build_residue_labels,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def backend():

    scene, report = build_spatial_circuit(
        ROOT,
        "1AAP",
        mode="combined",
    )

    records, _ = enrich_spatial_geometry(
        scene,
        report,
    )

    return scene, records


@pytest.fixture(scope="module")
def hydrogen_geometry(backend):

    _, records = backend

    rows = [
        row for row in records
        if row.get("hydrogen_geometry_verified")
    ]

    assert len(rows) == 1

    return rows[0]["hydrogen_geometry"]


def test_reconstructed_distance(hydrogen_geometry):

    result = reconstruct_geometry(
        hydrogen_geometry
    )

    assert result["distance_error_A"] <= 0.02


def test_donor_hydrogen_length(hydrogen_geometry):

    result = reconstruct_geometry(
        hydrogen_geometry
    )

    distance = np.linalg.norm(
        result["donor"] - result["hydrogen"]
    )

    assert distance == pytest.approx(
        result["DH_A"]
    )


def test_hydrogen_acceptor_length(hydrogen_geometry):

    result = reconstruct_geometry(
        hydrogen_geometry
    )

    distance = np.linalg.norm(
        result["acceptor"] - result["hydrogen"]
    )

    assert distance == pytest.approx(
        result["HA_A"]
    )


def test_reconstructed_angle(hydrogen_geometry):

    result = reconstruct_geometry(
        hydrogen_geometry
    )

    a = result["donor"] - result["hydrogen"]
    b = result["acceptor"] - result["hydrogen"]

    cosine = np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    angle = np.degrees(
        np.arccos(np.clip(cosine, -1, 1))
    )

    assert angle == pytest.approx(
        result["angle_deg"]
    )


def test_invalid_geometry(hydrogen_geometry):

    invalid = dict(hydrogen_geometry)

    invalid["donor_acceptor_distance_A"] = 100

    with pytest.raises(ValueError):

        reconstruct_geometry(invalid)


def test_nonfinite_geometry(hydrogen_geometry):

    invalid = dict(hydrogen_geometry)

    invalid["DHA_angle_deg"] = float("nan")

    with pytest.raises(ValueError):

        reconstruct_geometry(invalid)


def test_residue_label_count(backend):

    scene, records = backend

    data = build_residue_labels(
        records,
        scene["ligand_xyz"],
    )

    assert len(data["labels"]) == 3


def test_residue_identity(backend):

    scene, records = backend

    data = build_residue_labels(
        records,
        scene["ligand_xyz"],
    )

    assert set(data["labels"]) == {
        "GLU3.A",
        "GLU7.A",
        "ARG42.A",
    }


def test_finite_label_positions(backend):

    scene, records = backend

    data = build_residue_labels(
        records,
        scene["ligand_xyz"],
    )

    assert np.isfinite(
        data["positions"]
    ).all()


def test_label_offsets(backend):

    scene, records = backend

    data = build_residue_labels(
        records,
        scene["ligand_xyz"],
    )

    distances = np.linalg.norm(
        data["positions"] - data["anchors"],
        axis=1,
    )

    assert np.allclose(distances, 1.8)


def test_original_coordinates_preserved(backend):

    scene, records = backend

    original = scene["ligand_xyz"].copy()

    build_residue_labels(
        records,
        scene["ligand_xyz"],
    )

    assert np.array_equal(
        original,
        scene["ligand_xyz"],
    )


def test_empty_records(backend):

    scene, _ = backend

    data = build_residue_labels(
        [],
        scene["ligand_xyz"],
    )

    assert len(data["labels"]) == 0
