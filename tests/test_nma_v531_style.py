
"""
Regression tests for NMA V5.3.1
interaction style compatibility.
"""

import sys

from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from molarch.visualization.nma_v4.interaction_style import (
    DASH_PROFILES,
    normalize_style,
    compatible_record_style,
    validate_interaction_styles,
)

from molarch.visualization.interaction_rendering import (
    dashed_tube,
)


@pytest.mark.parametrize(
    "interaction_type",
    list(DASH_PROFILES),
)
def test_missing_dash_properties(
    interaction_type,
):

    raw = {
        "color": "#32965D",
        "radius": 0.05,
    }

    style = normalize_style(
        interaction_type,
        raw,
    )

    assert style["dash_length"] > 0

    assert style["gap_length"] >= 0

    assert style["radius"] > 0


def test_source_dictionary_preserved():

    original = {
        "color": "#D94848",
        "radius": 0.06,
    }

    snapshot = original.copy()

    normalize_style(
        "geometric_overlap",
        original,
    )

    assert original == snapshot


def test_original_color_preserved():

    original = {
        "color": "#E88B32",
    }

    style = normalize_style(
        "geometric_overlap",
        original,
    )

    assert style["color"] == "#E88B32"


def test_original_radius_preserved():

    style = normalize_style(
        "geometric_overlap",
        {
            "color": "#E88B32",
            "radius": 0.045,
        },
    )

    assert style["radius"] == 0.045


def test_existing_dash_properties_preserved():

    style = normalize_style(
        "Hydrophobic",
        {
            "color": "#D39B32",
            "radius": 0.05,
            "dash_length": 0.30,
            "gap_length": 0.20,
        },
    )

    assert style["dash_length"] == 0.30

    assert style["gap_length"] == 0.20


def test_unknown_type_rejected():

    with pytest.raises(ValueError):

        normalize_style(
            "UnknownType",
            {"color": "#FFFFFF"},
        )


def test_missing_color_rejected():

    with pytest.raises(KeyError):

        normalize_style(
            "Hydrophobic",
            {},
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("radius", 0),
        ("radius", -0.2),
        ("dash_length", 0),
        ("dash_length", -0.3),
        ("gap_length", -0.1),
        ("radius", float("nan")),
        ("dash_length", float("inf")),
    ],
)
def test_invalid_properties(key, value):

    with pytest.raises(ValueError):

        normalize_style(
            "Hydrophobic",
            {
                "color": "#D39B32",
                key: value,
            },
        )


@pytest.fixture(scope="module")
def actual_records():

    from molarch.visualization.structure import (
        resolve_complex,
        load_protein_atoms,
        load_ligand,
    )

    from molarch.visualization.integration import (
        load_unified_dataset,
        validate_scene_anchors,
    )

    stem, protein_path, ligand_path = (
        resolve_complex(ROOT, "1AAP")
    )

    protein = load_protein_atoms(
        protein_path
    )

    ligand, _ = load_ligand(
        ligand_path
    )

    dataset, _ = load_unified_dataset(
        ROOT,
        stem,
    )

    records, mappings, report = (
        validate_scene_anchors(
            dataset,
            ligand,
            protein,
            mode="combined",
        )
    )

    return records


def test_real_dataset_style_contract(
    actual_records,
):

    report = validate_interaction_styles(
        actual_records
    )

    assert (
        report["status"]
        == "PASS_INTERACTION_STYLE_CONTRACT"
    )

    assert report["validated_records"] == 6


def test_real_dataset_geometry(
    actual_records,
):

    for record in actual_records:

        style = compatible_record_style(
            record
        )

        start = np.asarray(
            record["ligand"]["xyz"],
            dtype=float,
        )

        end = np.asarray(
            record["protein"]["xyz"],
            dtype=float,
        )

        mesh = dashed_tube(
            start,
            end,
            radius=style["radius"],
            dash_length=style["dash_length"],
            gap_length=style["gap_length"],
        )

        assert mesh.n_points > 0

        assert mesh.n_cells > 0

        assert np.isfinite(
            mesh.points
        ).all()


def test_renderer_uses_compatible_style():

    import scripts.render_nma_v53 as renderer

    assert (
        renderer.compatible_record_style
        is compatible_record_style
    )
