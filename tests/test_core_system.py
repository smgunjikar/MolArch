import json

import numpy as np
import pytest

from molarch.core import Atom, Bond, MolecularSystem, MolecularTopology, convert_length


def make_system():
    atoms = (
        Atom(index=0, name="C1", element="c", residue_name="LIG", residue_number=1),
        Atom(index=1, name="O1", element="O", residue_name="LIG", residue_number=1),
        Atom(index=2, name="N", element="N", residue_name="ALA", residue_number=2, chain_id="A"),
    )
    topology = MolecularTopology(atoms, (Bond(0, 1, 1.0),))
    return MolecularSystem("fixture", topology, [[0, 0, 0], [1.2, 0, 0], [2, 0, 0]])


def test_system_counts_and_canonical_units():
    system = make_system()
    assert system.atom_count == 3
    assert system.bond_count == 1
    assert system.coordinate_unit == "angstrom"
    assert system.topology.atoms[0].element == "C"


def test_nm_coordinates_are_converted_to_angstrom():
    system = MolecularSystem("nm", make_system().topology, [[0, 0, 0], [0.12, 0, 0], [0.2, 0, 0]], coordinate_unit="nm")
    assert system.coordinates[1, 0] == pytest.approx(1.2)


def test_coordinate_array_is_read_only():
    system = make_system()
    with pytest.raises(ValueError):
        system.coordinates[0, 0] = 99


def test_constructor_copies_input_coordinates():
    coords = np.zeros((3, 3))
    system = MolecularSystem("copy", make_system().topology, coords)
    coords[0, 0] = 100
    assert system.coordinates[0, 0] == 0


@pytest.mark.parametrize("coords", [
    [[0, 0], [1, 2], [3, 4]],
    [[0, 0, 0], [1, 0, 0]],
    [[0, 0, 0], [float("nan"), 0, 0], [1, 1, 1]],
])
def test_invalid_coordinates_rejected(coords):
    with pytest.raises(ValueError):
        MolecularSystem("bad", make_system().topology, coords)


def test_topology_requires_contiguous_ordered_indices():
    atoms = (Atom(1, "C", "C", "LIG", 1),)
    with pytest.raises(ValueError, match="contiguous"):
        MolecularTopology(atoms)


def test_bond_out_of_range_rejected():
    with pytest.raises(ValueError, match="outside"):
        MolecularTopology(make_system().topology.atoms, (Bond(0, 9),))


def test_self_bond_rejected():
    with pytest.raises(ValueError, match="itself"):
        Bond(1, 1)


def test_duplicate_bond_rejected_even_if_reversed():
    with pytest.raises(ValueError, match="Duplicate bond"):
        MolecularTopology(make_system().topology.atoms, (Bond(0, 1), Bond(1, 0)))


def test_metadata_must_be_json_compatible():
    with pytest.raises(ValueError, match="JSON-compatible"):
        MolecularSystem("bad-meta", make_system().topology, np.zeros((3, 3)), {"x": object()})


def test_round_trip_json_representation():
    system = make_system()
    encoded = json.dumps(system.to_dict(), allow_nan=False)
    restored = MolecularSystem.from_dict(json.loads(encoded))
    assert restored.name == system.name
    assert restored.topology == system.topology
    np.testing.assert_allclose(restored.coordinates, system.coordinates)


def test_schema_version_rejected():
    payload = make_system().to_dict()
    payload["schema_version"] = 999
    with pytest.raises(ValueError, match="schema version"):
        MolecularSystem.from_dict(payload)


def test_selection_reindexes_atoms_and_keeps_internal_bonds():
    selected = make_system().select_atoms([1, 0], name="ligand")
    assert selected.name == "ligand"
    assert [a.index for a in selected.topology.atoms] == [0, 1]
    assert selected.bond_count == 1
    assert selected.topology.bonds[0].canonical_pair == (0, 1)
    assert selected.topology.atoms[0].source_index == 1


def test_selection_drops_cross_boundary_bonds():
    selected = make_system().select_atoms([0, 2])
    assert selected.atom_count == 2
    assert selected.bond_count == 0


def test_selection_rejects_duplicates_and_bad_indices():
    with pytest.raises(ValueError, match="duplicate"):
        make_system().select_atoms([0, 0])
    with pytest.raises(IndexError):
        make_system().select_atoms([3])


def test_with_coordinates_returns_new_system():
    system = make_system()
    changed = system.with_coordinates([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    assert system.coordinates[0, 0] == 0
    assert changed.coordinates[0, 0] == 1


def test_unit_conversion():
    np.testing.assert_allclose(convert_length([1.0], from_unit="nm", to_unit="angstrom"), [10.0])
    np.testing.assert_allclose(convert_length([10.0], from_unit="angstrom", to_unit="nm"), [1.0])


def test_unknown_unit_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        convert_length([1.0], from_unit="bohr", to_unit="angstrom")
