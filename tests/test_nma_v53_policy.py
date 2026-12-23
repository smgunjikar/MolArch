
"""
Tests for MolArch NMA V5.3 protein network policy.
"""

from types import SimpleNamespace

import pytest

from molarch.visualization.nma_v4.network_policy import (
    probable_peptide_bond,
    classify_protein_pair,
    build_protein_network_policy,
)


def atom(
    serial,
    name,
    element,
    residue_number,
    xyz,
    chain="A",
    residue="GLU",
    insertion_code="",
):

    return SimpleNamespace(
        serial=serial,
        name=name,
        element=element,
        residue_number=residue_number,
        chain=chain,
        residue=residue,
        insertion_code=insertion_code,

        residue_key=(
            chain,
            residue_number,
            insertion_code,
            residue,
        ),

        label=(
            f"{residue}"
            f"{residue_number}.{chain}"
        ),

        xyz=xyz,
    )


@pytest.fixture
def peptide_atoms():

    a = atom(
        1, "C", "C", 3,
        (0.0, 0.0, 0.0),
    )

    b = atom(
        2, "N", "N", 4,
        (1.33, 0.0, 0.0),
        residue="VAL",
    )

    return a, b


def test_probable_peptide(peptide_atoms):

    a, b = peptide_atoms

    assert probable_peptide_bond(
        a, b, 1.33
    )


def test_reverse_atom_order(peptide_atoms):

    a, b = peptide_atoms

    assert probable_peptide_bond(
        b, a, 1.33
    )


def test_long_peptide_distance(peptide_atoms):

    a, b = peptide_atoms

    assert not probable_peptide_bond(
        a, b, 2.5
    )


def test_different_chain(peptide_atoms):

    a, b = peptide_atoms

    b.chain = "B"

    assert not probable_peptide_bond(
        a, b, 1.33
    )


def test_nonsequential_residues(peptide_atoms):

    a, b = peptide_atoms

    b.residue_number = 8

    assert not probable_peptide_bond(
        a, b, 1.33
    )


def test_insertion_code(peptide_atoms):

    a, b = peptide_atoms

    b.insertion_code = "A"

    assert not probable_peptide_bond(
        a, b, 1.33
    )


def test_same_residue():

    a = atom(
        1, "CA", "C", 3,
        (0.0, 0.0, 0.0),
    )

    b = atom(
        2, "CB", "C", 3,
        (1.5, 0.0, 0.0),
    )

    assert classify_protein_pair(
        a, b, 1.5
    ) == "same_residue_excluded"


def test_short_nonpeptide():

    a = atom(
        1, "O", "O", 3,
        (0.0, 0.0, 0.0),
    )

    b = atom(
        2, "O", "O", 5,
        (1.6, 0.0, 0.0),
    )

    assert classify_protein_pair(
        a, b, 1.6
    ) == "unresolved_short_distance"


def test_normal_proximity():

    a = atom(
        1, "O", "O", 3,
        (0.0, 0.0, 0.0),
    )

    b = atom(
        2, "N", "N", 8,
        (3.5, 0.0, 0.0),
    )

    assert classify_protein_pair(
        a, b, 3.5
    ) == "protein_protein_proximity"


def test_zero_distance_rejected(peptide_atoms):

    a, b = peptide_atoms

    with pytest.raises(RuntimeError):

        classify_protein_pair(
            a, b, 0.0
        )


def test_policy_layers(peptide_atoms):

    a, b = peptide_atoms

    c = atom(
        3, "O", "O", 8,
        (0.0, 3.0, 0.0),
    )

    layers, report = (
        build_protein_network_policy(
            [a, b, c],
            [0, 1, 2],
            cutoff=4.0,
        )
    )

    assert len(
        layers["probable_peptide_connectivity"]
    ) == 1

    assert len(
        layers["protein_protein_proximity"]
    ) == 2

    assert report["all_protein_pairs"] == 3

    assert report[
        "coordinates_modified"
    ] is False


def test_duplicate_indices(peptide_atoms):

    with pytest.raises(RuntimeError):

        build_protein_network_policy(
            list(peptide_atoms),
            [0, 0, 1],
        )


def test_invalid_index(peptide_atoms):

    with pytest.raises(RuntimeError):

        build_protein_network_policy(
            list(peptide_atoms),
            [0, 2],
        )


def test_invalid_cutoff(peptide_atoms):

    with pytest.raises(RuntimeError):

        build_protein_network_policy(
            list(peptide_atoms),
            [0, 1],
            cutoff=-1,
        )
