import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist

from molarch.structure import (
    coordinates,
    heavy_atoms
)


VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "H": 1.20
}


CONTACT_COLUMNS = [
    "ligand_uid",
    "ligand_atom",
    "ligand_element",
    "protein_uid",
    "protein_atom",
    "protein_element",
    "chain",
    "residue",
    "resid",
    "icode",
    "residue_label",
    "distance_angstrom",
    "vdw_overlap_angstrom",
    "interaction_type",
    "ligand_x",
    "ligand_y",
    "ligand_z",
    "protein_x",
    "protein_y",
    "protein_z"
]


def calculate_contacts(
    protein,
    ligand,
    cutoff=4.5
):

    if cutoff <= 0:
        raise ValueError("Invalid contact cutoff")

    protein = heavy_atoms(protein)
    ligand = heavy_atoms(ligand)

    pxyz = coordinates(protein)
    lxyz = coordinates(ligand)

    distances = cdist(lxyz, pxyz)

    rows = []

    for i, j in np.argwhere(
        distances <= cutoff
    ):

        la = ligand[i]
        pa = protein[j]

        distance = float(distances[i, j])

        overlap = (
            VDW_RADII[la.element]
            + VDW_RADII[pa.element]
            - distance
        )

        rows.append({
            "ligand_uid": la.uid,
            "ligand_atom": la.name,
            "ligand_element": la.element,
            "protein_uid": pa.uid,
            "protein_atom": pa.name,
            "protein_element": pa.element,
            "chain": pa.chain,
            "residue": pa.residue,
            "resid": pa.resid,
            "icode": pa.icode,
            "residue_label": pa.residue_label,
            "distance_angstrom": distance,
            "vdw_overlap_angstrom": overlap,
            "interaction_type": "Proximity",
            "ligand_x": la.xyz[0],
            "ligand_y": la.xyz[1],
            "ligand_z": la.xyz[2],
            "protein_x": pa.xyz[0],
            "protein_y": pa.xyz[1],
            "protein_z": pa.xyz[2]
        })

    contacts = pd.DataFrame(
        rows,
        columns=CONTACT_COLUMNS
    )

    contacts = contacts.sort_values(
        "distance_angstrom"
    ).reset_index(drop=True)

    return contacts


def residue_summary(contacts):

    columns = [
        "chain",
        "residue",
        "resid",
        "icode",
        "residue_label"
    ]

    summary = (
        contacts.groupby(
            columns,
            dropna=False
        )
        .agg(
            contact_count=(
                "distance_angstrom",
                "size"
            ),
            minimum_distance=(
                "distance_angstrom",
                "min"
            ),
            mean_distance=(
                "distance_angstrom",
                "mean"
            ),
            ligand_atom_count=(
                "ligand_uid",
                "nunique"
            ),
            protein_atom_count=(
                "protein_uid",
                "nunique"
            )
        )
        .reset_index()
        .sort_values(
            "minimum_distance"
        )
    )

    return summary


def validate_contacts(contacts, cutoff):

    if contacts.empty:
        raise ValueError("No contacts detected")

    ligand_xyz = contacts[
        ["ligand_x", "ligand_y", "ligand_z"]
    ].to_numpy()

    protein_xyz = contacts[
        ["protein_x", "protein_y", "protein_z"]
    ].to_numpy()

    recalculated = np.linalg.norm(
        ligand_xyz - protein_xyz,
        axis=1
    )

    recorded = contacts[
        "distance_angstrom"
    ].to_numpy()

    if not np.allclose(
        recalculated,
        recorded,
        atol=1e-8,
        rtol=0
    ):
        raise ValueError("Contact distance mismatch")

    if np.any(recorded > cutoff + 1e-8):
        raise ValueError("Contact cutoff violation")

    if contacts.duplicated(
        ["ligand_uid", "protein_uid"]
    ).any():
        raise ValueError("Duplicate atom-pair contacts")

    return {
        "contact_count": int(len(contacts)),
        "contacting_residues": int(
            contacts["residue_label"].nunique()
        ),
        "minimum_distance": float(recorded.min()),
        "maximum_distance": float(recorded.max()),
        "mean_distance": float(recorded.mean()),
        "contacts_below_2A": int(
            np.count_nonzero(recorded < 2.0)
        ),
        "vdw_overlap_above_0_4A": int(
            (
                contacts["vdw_overlap_angstrom"] > 0.4
            ).sum()
        ),
        "distance_validation": "PASS"
    }