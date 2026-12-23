
from pathlib import Path

import numpy as np
import pytest

from molarch.visualization.circuit_3d import (
    build_spatial_circuit,
)

from molarch.visualization.circuit_geometry import (
    enrich_spatial_geometry,
)

from molarch.visualization.circuit_atlas import (
    build_register,
    compose_atlas,
    interaction_style,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def records():

    scene, report = build_spatial_circuit(
        ROOT,
        "1AAP",
        mode="combined",
    )

    rows, _ = enrich_spatial_geometry(
        scene,
        report,
    )

    return rows


@pytest.fixture(scope="module")
def atlas(records):

    pixels = np.full(
        (670, 940, 3),
        255,
        dtype=np.uint8,
    )

    # Synthetic viewport for layout testing only.

    pixels[200:450, 250:700] = [180, 145, 65]

    return compose_atlas(
        pixels,
        records,
        "1AAP",
    )


def test_register_count(records):

    assert len(build_register(records)) == 6


def test_unique_ids(records):

    register = build_register(records)

    assert len({
        row["interaction_id"]
        for row in register
    }) == 6


def test_duplicate_rejected(records):

    with pytest.raises(RuntimeError):

        build_register([
            records[0],
            records[0],
        ])


def test_large_overlap_style():

    label, color = interaction_style({
        "interaction_type": "geometric_overlap",
        "severity": "large_overlap",
    })

    assert label == "Large overlap warning"
    assert color == "#D94848"


def test_overlap_warning_style():

    label, color = interaction_style({
        "interaction_type": "geometric_overlap",
        "severity": "warning",
    })

    assert label == "Overlap warning"
    assert color == "#E88B32"


def test_hydrogen_style():

    label, _ = interaction_style({
        "interaction_type": "HBAcceptor",
    })

    assert label == "H-bond candidate"


def test_register_residues(records):

    register = build_register(records)

    assert {
        row["residue"]
        for row in register
    } == {
        "GLU3.A",
        "GLU7.A",
        "ARG42.A",
    }


def test_atlas_dimensions(atlas):

    assert atlas[0].shape == (1200, 1600, 3)


def test_atlas_dtype(atlas):

    assert atlas[0].dtype == np.uint8


def test_atlas_not_blank(atlas):

    assert np.std(atlas[0]) > 0


def test_atlas_status(atlas):

    assert atlas[1]["status"] == (
        "PASS_MIC_ATLAS_COMPOSITION"
    )


def test_atlas_candidates(atlas):

    assert atlas[1]["candidate_count"] == 4


def test_atlas_warnings(atlas):

    assert atlas[1]["warning_count"] == 2


def test_atlas_hydrogen_geometry(atlas):

    assert atlas[1]["hydrogen_geometry_count"] == 1


def test_atlas_text_bounds(atlas):

    assert atlas[1]["text_bounds_checked"] > 20


def test_atlas_scientific_limitations(atlas):

    assert atlas[1]["publication_ready"] is False
