
"""
MolArch NMA V5.1
Coordinate-grounded molecular surface coloring.

Color schemes:
    contact
    chain
    element
    distance
    monochrome

The input molecular surface is not geometrically
modified by the coloring operation.
"""

from collections import Counter

import numpy as np

from scipy.spatial import cKDTree


PALETTES = {
    "reference": {
        "context": "#E8EBED",
        "contact": "#58B368",
    },
    "contrast": {
        "context": "#D9DEE3",
        "contact": "#36A653",
    },
    "blue": {
        "context": "#E4E9EF",
        "contact": "#498BC5",
    },
}


CHAIN_COLORS = [
    "#58B368",
    "#619BD0",
    "#D59D45",
    "#A17AC5",
    "#58B9B1",
    "#CF7885",
]


ELEMENT_COLORS = {
    "C": "#C4CCD3",
    "N": "#3975C5",
    "O": "#D84C4C",
    "S": "#E5BE38",
    "P": "#E99843",
    "H": "#EEEEEE",
}


def hex_to_rgb(color):

    color = color.lstrip("#")

    if len(color) != 6:

        raise ValueError(
            f"Invalid color: {color}"
        )

    return np.array(
        [
            int(color[0:2], 16),
            int(color[2:4], 16),
            int(color[4:6], 16),
        ],
        dtype=float,
    )


def color_surface(
    mesh,
    protein_atoms,
    ligand_xyz,
    contacting_residues,
    scheme="contact",
    palette="reference",
    blend_width=0.65,
):

    if palette not in PALETTES:

        raise ValueError(
            f"Unknown palette: {palette}"
        )

    if scheme not in {
        "contact",
        "chain",
        "element",
        "distance",
        "monochrome",
    }:

        raise ValueError(
            f"Unknown scheme: {scheme}"
        )

    if not protein_atoms:

        raise ValueError(
            "Protein atom list is empty"
        )

    if blend_width <= 0:

        raise ValueError(
            "Blend width must be positive"
        )

    ligand_xyz = np.asarray(
        ligand_xyz,
        dtype=float,
    )

    xyz = np.asarray(
        [atom.xyz for atom in protein_atoms],
        dtype=float,
    )

    if not (
        np.isfinite(xyz).all()
        and np.isfinite(ligand_xyz).all()
    ):

        raise ValueError(
            "Nonfinite molecular coordinates"
        )

    if (
        ligand_xyz.ndim != 2
        or ligand_xyz.shape[1] != 3
        or len(ligand_xyz) == 0
    ):

        raise ValueError(
            "Invalid ligand coordinates"
        )

    if mesh.n_points == 0:

        raise ValueError(
            "Molecular surface is empty"
        )

    original_points = mesh.points.copy()

    colored = mesh.copy(deep=True)

    points = np.asarray(
        colored.points,
        dtype=float,
    )

    base_rgb = hex_to_rgb(
        PALETTES[palette]["context"]
    )

    contact_rgb = hex_to_rgb(
        PALETTES[palette]["contact"]
    )

    tree = cKDTree(xyz)

    _, nearest_indices = tree.query(
        points,
        k=1,
    )

    contacts = {
        tuple(key)
        for key in contacting_residues
    }

    contact_mask = np.array(
        [
            atom.residue_key in contacts
            for atom in protein_atoms
        ],
        dtype=bool,
    )

    nearest_contact = (
        contact_mask[nearest_indices]
    )

    rgb = np.repeat(
        base_rgb[None, :],
        len(points),
        axis=0,
    )

    ligand_distances, _ = (
        cKDTree(ligand_xyz).query(
            points,
            k=1,
        )
    )

    if scheme == "contact":

        if contact_mask.any():

            contact_distances, _ = (
                cKDTree(
                    xyz[contact_mask]
                ).query(points, k=1)
            )

            if (~contact_mask).any():

                context_distances, _ = (
                    cKDTree(
                        xyz[~contact_mask]
                    ).query(points, k=1)
                )

                score = np.clip(
                    (
                        context_distances
                        - contact_distances
                    ) / blend_width,
                    -1.0,
                    1.0,
                )

                weights = (
                    score + 1.0
                ) / 2.0

            else:

                weights = np.ones(
                    len(points)
                )

            rgb = (
                base_rgb[None, :]
                * (1.0 - weights[:, None])
                +
                contact_rgb[None, :]
                * weights[:, None]
            )

    elif scheme == "chain":

        chains = sorted(
            {
                atom.chain
                for atom in protein_atoms
            }
        )

        mapping = {
            chain: hex_to_rgb(
                CHAIN_COLORS[
                    index % len(CHAIN_COLORS)
                ]
            )
            for index, chain in enumerate(chains)
        }

        rgb = np.array(
            [
                mapping[
                    protein_atoms[index].chain
                ]
                for index in nearest_indices
            ]
        )

    elif scheme == "element":

        rgb = np.array(
            [
                hex_to_rgb(
                    ELEMENT_COLORS.get(
                        protein_atoms[index]
                        .element.upper(),
                        "#B9C2CC",
                    )
                )
                for index in nearest_indices
            ]
        )

    elif scheme == "distance":

        near = hex_to_rgb("#167A53")

        far = hex_to_rgb("#E5E9EF")

        weights = np.clip(
            ligand_distances / 8.0,
            0.0,
            1.0,
        )

        rgb = (
            near[None, :]
            * (1.0 - weights[:, None])
            +
            far[None, :]
            * weights[:, None]
        )

    rgb = np.clip(
        np.rint(rgb),
        0,
        255,
    ).astype(np.uint8)

    colored.point_data["surface_rgb"] = rgb

    colored.point_data["ligand_distance_A"] = (
        ligand_distances
    )

    colored.point_data["contact_region"] = (
        nearest_contact.astype(np.uint8)
    )

    displacement = float(
        np.max(
            np.linalg.norm(
                colored.points - original_points,
                axis=1,
            )
        )
    )

    if displacement > 1e-9:

        raise RuntimeError(
            "Surface coloring modified geometry"
        )

    unique_colors = int(
        len(np.unique(rgb, axis=0))
    )

    report = {
        "status": "PASS_SURFACE_COLORING",
        "scheme": scheme,
        "palette": palette,
        "surface_vertices": int(mesh.n_points),
        "unique_rgb_colors": unique_colors,
        "contact_associated_atoms": int(
            contact_mask.sum()
        ),
        "contact_associated_vertices": int(
            nearest_contact.sum()
        ),
        "contact_region_fraction": float(
            nearest_contact.mean()
        ),
        "chain_counts": dict(
            Counter(
                atom.chain
                for atom in protein_atoms
            )
        ),
        "maximum_surface_displacement_A": (
            displacement
        ),
        "physical_property_mapping": (
            scheme == "distance"
        ),
        "electrostatic_potential_calculated": False,
        "surface_definition_modified": False,
    }

    return colored, report
