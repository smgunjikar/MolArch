
"""
MolArch MIC V3 PortMap regression tests.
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

from molarch.visualization.circuit_portmap import (
    assign_ports,
    build_portmap,
    validate_port_labels,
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
def portmap(backend):

    mol, report = backend

    return build_portmap(
        mol,
        report,
        "1AAP",
    )


@pytest.fixture(scope="module")
def xml_root(portmap):

    return ET.fromstring(portmap[0])


def test_portmap_status(portmap):

    assert portmap[1]["status"] == (
        "PASS_MIC_V3_PORTMAP_LAYOUT"
    )


def test_ligand_atoms(portmap):

    assert portmap[1]["ligand_atoms"] == 33


def test_ligand_bonds(portmap):

    assert portmap[1]["ligand_bonds"] == 36


def test_residue_groups(portmap):

    assert portmap[1]["residue_groups"] == 3


def test_interaction_records(portmap):

    assert portmap[1]["interaction_records"] == 6


def test_rendered_records(portmap):

    assert portmap[1]["rendered_records"] == 6


def test_unique_ports(portmap):

    assert portmap[1]["unique_ports"] == 5


def test_shared_ports(portmap):

    assert portmap[1]["shared_ports"] == 1


def test_shared_carbon_identity(backend):

    ports = assign_ports(
        backend[1]["interactions"]
    )

    assert len(
        ports[10]["interaction_ids"]
    ) == 2

    assert ports[10]["element"] == "C"


def test_port_atom_indices(backend):

    ports = assign_ports(
        backend[1]["interactions"]
    )

    assert set(ports) == {
        1, 3, 5, 6, 10
    }


def test_unique_port_ids(backend):

    ports = assign_ports(
        backend[1]["interactions"]
    )

    ids = [
        port["port_id"]
        for port in ports.values()
    ]

    assert len(ids) == len(set(ids))


def test_native_svg(xml_root):

    assert not xml_root.findall(
        ".//svg:image", NS
    )


def test_no_long_routes(portmap):

    assert portmap[1][
        "long_interaction_routes"
    ] == 0


def test_port_collision(portmap):

    assert validate_port_labels(
        portmap[1]["ports"]
    )


def test_collision_rejected():

    label = {
        "label_position": [100, 100],
        "radius": 21,
    }

    with pytest.raises(RuntimeError):

        validate_port_labels([
            label.copy(),
            label.copy(),
        ])


def test_finite_coordinates(portmap):

    for port in portmap[1]["ports"]:

        assert np.isfinite(
            port["atom_position"]
        ).all()

        assert np.isfinite(
            port["label_position"]
        ).all()


def test_record_preservation(backend, portmap):

    expected = Counter(
        row["interaction_id"]
        for row in backend[1]["interactions"]
    )

    actual = Counter(
        portmap[1]["rendered_interaction_ids"]
    )

    assert actual == expected


def test_svg_record_mapping(backend, xml_root):

    expected = {
        row["interaction_id"]: row["ligand_index"]
        for row in backend[1]["interactions"]
    }

    groups = xml_root.findall(
        ".//svg:g[@data-interaction-id]",
        NS,
    )

    actual = {
        node.attrib["data-interaction-id"]:
        int(node.attrib["data-ligand-index"])
        for node in groups
    }

    assert actual == expected


def test_port_record_mapping(backend, portmap):

    expected = {
        row["interaction_id"]: row["ligand_index"]
        for row in backend[1]["interactions"]
    }

    actual = {}

    for port in portmap[1]["ports"]:

        for identifier in port["interaction_ids"]:

            actual[identifier] = port["ligand_index"]

    assert actual == expected


def test_depiction_coordinates_preserved(backend):

    mol, report = backend

    before = mol.GetConformer().GetPositions().copy()

    build_portmap(
        mol,
        report,
        "1AAP",
    )

    after = mol.GetConformer().GetPositions()

    assert np.array_equal(before, after)


def test_rasterization(portmap):

    svg_bytes, layout = portmap

    width, height = layout["canvas"]

    png = cairosvg.svg2png(
        bytestring=svg_bytes,
        output_width=width,
        output_height=height,
    )

    with Image.open(io.BytesIO(png)) as image:

        assert image.size == (width, height)

        pixels = np.asarray(
            image.convert("RGB")
        )

        assert np.std(pixels) > 0


def test_scientific_limitations(portmap):

    assert portmap[1]["publication_ready"] is False

    assert portmap[1]["visual_acceptance"] is False

    assert portmap[1][
        "global_bond_crossing_free_verified"
    ] is False
