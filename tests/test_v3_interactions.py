
from pathlib import Path
from copy import deepcopy
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from molarch.visualization.interactions import (
    distance_A,
    validate_angle,
    select_interactions,
    optional_float,
    verify_hash,
    sha256_file,
)


def test_distance_calculation():

    assert distance_A(
        [0, 0, 0],
        [3, 4, 0]
    ) == pytest.approx(5.0)


def test_distance_symmetry():

    a = [1, 2, 3]
    b = [4, 5, 6]

    assert distance_A(a, b) == pytest.approx(
        distance_A(b, a)
    )


def test_invalid_coordinates():

    with pytest.raises(ValueError):

        distance_A(
            [float("nan"), 0, 0],
            [1, 1, 1]
        )


def test_invalid_coordinate_shape():

    with pytest.raises(ValueError):

        distance_A(
            [0, 0],
            [1, 1]
        )


def test_optional_angle():

    assert optional_float("") is None

    assert optional_float(None) is None

    assert optional_float("150.0") == 150.0


def test_valid_angle():

    validate_angle(0)
    validate_angle(150)
    validate_angle(180)
    validate_angle(None)


def test_invalid_angle():

    with pytest.raises(ValueError):

        validate_angle(181)


def test_negative_angle():

    with pytest.raises(ValueError):

        validate_angle(-1)


def test_hash_verification(tmp_path):

    path = tmp_path / "source.txt"

    path.write_text(
        "original",
        encoding="utf-8"
    )

    expected = sha256_file(path)

    assert verify_hash(
        path, expected
    ) == expected

    path.write_text(
        "modified",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        verify_hash(path, expected)


@pytest.fixture
def dataset():

    return {
        "status": "PASS_UNIFIED_ANCHOR_MAPPING",
        "chemical_interactions": [
            {
                "interaction_id": "INT_00001",
                "interaction_type": "VdWContact",
                "distance_A": 2.5,
                "heavy_atom_renderable": False,
                "all_atom_renderable": True,
                "style": {"priority": 3},
            },
            {
                "interaction_id": "INT_00002",
                "interaction_type": "Hydrophobic",
                "distance_A": 3.8,
                "heavy_atom_renderable": True,
                "all_atom_renderable": True,
                "style": {"priority": 2},
            },
            {
                "interaction_id": "INT_00003",
                "interaction_type": "HBAcceptor",
                "distance_A": 2.9,
                "heavy_atom_renderable": True,
                "all_atom_renderable": True,
                "style": {"priority": 1},
            },
        ],
        "geometric_warnings": [
            {
                "interaction_id": "GEO_00001",
                "interaction_type": "geometric_overlap",
                "distance_A": 2.68,
                "heavy_atom_renderable": True,
                "all_atom_renderable": True,
                "style": {"priority": 0},
            }
        ]
    }


def test_heavy_atom_filter(dataset):

    selected = select_interactions(
        dataset,
        mode="heavy"
    )

    assert len(selected) == 2

    assert all(
        row["heavy_atom_renderable"]
        for row in selected
    )


def test_all_atom_filter(dataset):

    selected = select_interactions(
        dataset,
        mode="all"
    )

    assert len(selected) == 3


def test_interaction_priority(dataset):

    selected = select_interactions(
        dataset,
        mode="all"
    )

    assert selected[0][
        "interaction_type"
    ] == "HBAcceptor"


def test_type_filter(dataset):

    selected = select_interactions(
        dataset,
        mode="heavy",
        types={"Hydrophobic"}
    )

    assert len(selected) == 1

    assert selected[0][
        "interaction_type"
    ] == "Hydrophobic"


def test_geometric_separation(dataset):

    selected = select_interactions(
        dataset,
        mode="all"
    )

    assert all(
        row["interaction_type"]
        != "geometric_overlap"
        for row in selected
    )


def test_geometric_inclusion(dataset):

    selected = select_interactions(
        dataset,
        mode="all",
        include_geometric=True
    )

    assert len(selected) == 4

    assert selected[0][
        "interaction_type"
    ] == "geometric_overlap"


def test_invalid_mode(dataset):

    with pytest.raises(ValueError):

        select_interactions(
            dataset,
            mode="unknown"
        )


def test_failed_dataset_rejected(dataset):

    dataset["status"] = "FAIL"

    with pytest.raises(ValueError):

        select_interactions(dataset)


def test_source_records_unchanged(dataset):

    original = deepcopy(dataset)

    select_interactions(
        dataset,
        mode="all",
        include_geometric=True
    )

    assert dataset == original
