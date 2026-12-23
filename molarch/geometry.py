from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv

from scipy.spatial.distance import cdist
from skimage.measure import marching_cubes
from rdkit import Chem

from molarch.structure import (
    parse_complex,
    coordinates,
    heavy_atoms
)


VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80
}


RESIDUE_COLORS = {
    "ALA": "#D4A76A",
    "VAL": "#D4A76A",
    "LEU": "#D4A76A",
    "ILE": "#D4A76A",
    "MET": "#D4A76A",
    "PRO": "#D4A76A",
    "PHE": "#B49A70",
    "TRP": "#B49A70",
    "TYR": "#B49A70",
    "ASP": "#D65F5F",
    "GLU": "#D65F5F",
    "ARG": "#507FC4",
    "LYS": "#507FC4",
    "HIS": "#507FC4",
    "SER": "#55A89A",
    "THR": "#55A89A",
    "ASN": "#55A89A",
    "GLN": "#55A89A",
    "CYS": "#C5B24C",
    "GLY": "#A6AAB0"
}


ELEMENT_COLORS = {
    "C": "#263D50",
    "O": "#D74646",
    "N": "#4679BD",
    "S": "#D6B74B",
    "P": "#D98B46"
}


def load_molecular_data(root, stem):

    root = Path(root)

    complex_path = (
        root / "data" / "normalized"
        / "complexes"
        / f"{stem}_normalized.pdb"
    )

    ligand_path = (
        root / "data" / "normalized"
        / "ligands"
        / f"{stem}_ligand.sdf"
    )

    contacts_path = (
        root / "outputs" / "intermediate"
        / "contacts"
        / f"{stem}_contacts.csv"
    )

    protein, ligand = parse_complex(complex_path)

    protein = heavy_atoms(protein)

    supplier = Chem.SDMolSupplier(
        str(ligand_path),
        removeHs=True,
        sanitize=True
    )

    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError("Invalid reconstructed ligand")

    mol = supplier[0]

    if mol.GetNumAtoms() != 33:
        raise ValueError("Unexpected ligand atom count")

    if mol.GetNumBonds() != 36:
        raise ValueError("Unexpected ligand bond count")

    ligand_xyz = mol.GetConformer().GetPositions()

    # Validate the SDF against the normalized PDB.
    # SDF coordinate serialization may round values.
    pdb_xyz = coordinates(ligand)

    distances = cdist(ligand_xyz, pdb_xyz)

    nearest = distances.argmin(axis=1)

    if len(set(nearest)) != len(ligand):
        raise ValueError("Non-unique coordinate mapping")

    error = float(distances.min(axis=1).max())

    if error > 0.001:
        raise ValueError(
            f"Ligand coordinate mismatch: {error}"
        )

    for i, j in enumerate(nearest):
        if mol.GetAtomWithIdx(i).GetSymbol() != ligand[j].element:
            raise ValueError("Ligand element mapping mismatch")

    contacts = pd.read_csv(
        contacts_path,
        keep_default_na=False
    )

    if contacts.empty:
        raise ValueError("Empty contact dataset")

    return protein, ligand, mol, contacts


def select_pocket_atoms(
    protein,
    ligand_xyz,
    cutoff=6.0
):

    pxyz = coordinates(protein)

    distances = cdist(
        pxyz,
        ligand_xyz
    ).min(axis=1)

    # Retain complete residues if any heavy atom
    # is within the pocket-selection cutoff.
    keys = {
        atom.residue_key
        for atom, distance in zip(protein, distances)
        if distance <= cutoff
    }

    pocket = [
        atom for atom in protein
        if atom.residue_key in keys
    ]

    if not pocket:
        raise ValueError("No pocket atoms selected")

    return pocket


def build_vdw_surface(
    atoms,
    spacing=0.35,
    padding=3.0
):

    xyz = coordinates(atoms)

    radii = np.array([
        VDW_RADII[a.element]
        for a in atoms
    ])

    lower = xyz.min(axis=0) - padding
    upper = xyz.max(axis=0) + padding

    shape = (
        np.ceil(
            (upper - lower) / spacing
        ).astype(int) + 1
    )

    if np.prod(shape, dtype=np.int64) > 25_000_000:
        raise MemoryError("Surface grid exceeds safety limit")

    field = np.full(
        tuple(shape),
        10.0,
        dtype=np.float32
    )

    # Signed distance approximation for the union
    # of atomic van der Waals spheres.
    for center, radius in zip(xyz, radii):

        reach = radius + 2 * spacing

        lo = np.maximum(
            np.floor(
                (center - reach - lower) / spacing
            ).astype(int),
            0
        )

        hi = np.minimum(
            np.ceil(
                (center + reach - lower) / spacing
            ).astype(int) + 1,
            shape
        )

        axes = [
            lower[k] + spacing * np.arange(lo[k], hi[k])
            for k in range(3)
        ]

        x, y, z = np.meshgrid(
            *axes,
            indexing="ij",
            sparse=True
        )

        local = np.sqrt(
            (x - center[0]) ** 2
            + (y - center[1]) ** 2
            + (z - center[2]) ** 2
        ) - radius

        region = tuple(
            slice(lo[k], hi[k])
            for k in range(3)
        )

        field[region] = np.minimum(
            field[region],
            local
        )

    vertices, faces, _, _ = marching_cubes(
        field,
        level=0.0,
        spacing=(spacing,) * 3,
        allow_degenerate=False
    )

    vertices += lower

    vtk_faces = np.column_stack([
        np.full(len(faces), 3),
        faces
    ]).ravel()

    mesh = pv.PolyData(
        vertices,
        vtk_faces
    )

    return mesh


def residue_surface_colors(mesh, atoms, contacts):

    from scipy.spatial import cKDTree

    tree = cKDTree(coordinates(atoms))

    _, nearest = tree.query(mesh.points)

    contact_labels = set(
        contacts["residue_label"]
    )

    colors = []

    for index in nearest:

        atom = atoms[index]

        if atom.residue_label in contact_labels:
            color = RESIDUE_COLORS.get(
                atom.residue,
                "#A6AAB0"
            )
        else:
            color = "#DCE3E8"

        color = color.lstrip("#")

        colors.append([
            int(color[i:i + 2], 16)
            for i in (0, 2, 4)
        ])

    return np.asarray(
        colors,
        dtype=np.uint8
    )


def shortest_residue_contacts(contacts):

    return (
        contacts
        .sort_values("distance_angstrom")
        .drop_duplicates("residue_label")
        .reset_index(drop=True)
    )


def ligand_bond_segments(mol):

    xyz = mol.GetConformer().GetPositions()

    segments = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        start = xyz[i]
        end = xyz[j]

        direction = end - start

        if np.linalg.norm(direction) < 1e-8:
            raise ValueError("Zero-length ligand bond")

        direction /= np.linalg.norm(direction)

        if bond.GetBondType() == Chem.BondType.DOUBLE:

            axis = np.eye(3)[
                np.argmin(np.abs(direction))
            ]

            perpendicular = np.cross(
                direction,
                axis
            )

            perpendicular /= np.linalg.norm(
                perpendicular
            )

            for sign in (-1, 1):

                offset = (
                    sign * 0.10 * perpendicular
                )

                segments.append(
                    (start + offset, end + offset)
                )

        else:

            segments.append(
                (start, end)
            )

    return segments