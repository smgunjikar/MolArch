
"""
MolArch MIC V3 native vector regression tests.
"""

from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET

import io

import cairosvg
import numpy as np
import pytest

from PIL import Image

from molarch.visualization.circuit import (
    build_circuit,
)

from molarch.visualization.circuit_vector import (
    native_ligand_svg,
    build_vector_circuit,
    group_interactions,
    validate_cards,
    SVG_NS,
)


ROOT = Path(__file__).resolve().parents[1]

NS = {"svg": SVG_NS}


@pytest.fixture(scope="module")
def backend():

    return build_circuit(
        ROOT,
        "1AAP",
        mode="combined",
    )


@pytest.fixture(scope="module")
def vector(backend):

    mol, report = backend

    return build_vector_circuit(
        mol,
        report,
        "1AAP",
    )


@pytest.fixture(scope="module")
def xml_root(vector):

    return ET.fromstring(vector[0])


def test_native_ligand(backend):

    mol, _ = backend

    svg, anchors = native_ligand_svg(mol)

    assert len(anchors) == 33

    assert not svg.findall(".//svg:image", NS)


def test_vector_status(vector):

    assert vector[1]["status"] == (
        "PASS_MIC_V3_VECTOR_LAYOUT"
    )


def test_vector_canvas(vector):

    assert vector[1]["canvas"] == [1800, 1350]


def test_no_embedded_raster(xml_root):

    assert not xml_root.findall(
        ".//svg:image", NS
    )


def test_grouped_residues(backend):

    groups = group_interactions(
        backend[1]["interactions"]
    )

    assert set(groups) == {
        "GLU3.A",
        "GLU7.A",
        "ARG42.A",
    }


def test_residue_record_distribution(backend):

    groups = group_interactions(
        backend[1]["interactions"]
    )

    assert {
        residue: len(rows)
        for residue, rows in groups.items()
    } == {
        "GLU3.A": 3,
        "GLU7.A": 2,
        "ARG42.A": 1,
    }


def test_three_residue_cards(vector):

    assert vector[1]["residue_cards"] == 3


def test_six_interaction_records(vector):

    assert vector[1]["interaction_records"] == 6


def test_six_rendered_connections(vector):

    assert vector[1]["rendered_connections"] == 6


def test_five_unique_atom_terminals(vector):

    assert vector[1]["unique_atom_terminals"] == 5


def test_shared_atom_terminal(vector):

    assert vector[1]["shared_atom_terminals"] == 1


def test_original_atom_mapping(backend, vector):

    expected = {
        row["interaction_id"]: row["ligand_index"]
        for row in backend[1]["interactions"]
    }

    actual = {
        row["interaction_id"]: row["ligand_index"]
        for row in vector[1]["connections"]
    }

    assert actual == expected


def test_original_residue_mapping(backend, vector):

    expected = {
        row["interaction_id"]: row["protein_residue"]
        for row in backend[1]["interactions"]
    }

    actual = {
        row["interaction_id"]: row["protein_residue"]
        for row in vector[1]["connections"]
    }

    assert actual == expected


def test_svg_interaction_ids(xml_root, backend):

    paths = xml_root.findall(
        ".//svg:path[@data-interaction-id]",
        NS,
    )

    expected = Counter(
        row["interaction_id"]
        for row in backend[1]["interactions"]
    )

    actual = Counter(
        path.attrib["data-interaction-id"]
        for path in paths
    )

    assert actual == expected


def test_route_endpoints(vector):

    for row in vector[1]["connections"]:

        assert row["route"][0] == row["drawing_anchor"]

        assert row["route"][-1] == row["card_endpoint"]


def test_route_coordinates_finite(vector):

    for row in vector[1]["connections"]:

        points = np.asarray(row["route"])

        assert np.isfinite(points).all()


def test_card_collision(vector):

    assert vector[1]["card_collision_check"] is True


def test_collision_rejected():

    card = {
        "x": 100,
        "y": 100,
        "width": 200,
        "height": 200,
    }

    with pytest.raises(RuntimeError):

        validate_cards([
            card.copy(),
            card.copy(),
        ])


def test_depiction_preserved(backend):

    mol, report = backend

    before = mol.GetConformer().GetPositions().copy()

    build_vector_circuit(
        mol,
        report,
        "1AAP",
    )

    after = mol.GetConformer().GetPositions()

    assert np.array_equal(before, after)


def test_svg_rasterization(vector):

    png = cairosvg.svg2png(
        bytestring=vector[0],
        output_width=1800,
        output_height=1350,
    )

    with Image.open(io.BytesIO(png)) as image:

        assert image.size == (1800, 1350)

        pixels = np.asarray(
            image.convert("RGB")
        )

        assert np.std(pixels) > 0


def test_scientific_limitations(vector):

    layout = vector[1]

    assert layout["publication_ready"] is False

    assert layout["visual_acceptance"] is False

    assert layout[
        "global_crossing_free_verified"
    ] is False
