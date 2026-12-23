
import numpy as np
import pyvista as pv


ELEMENT_COLORS = {
    "C": "#C89B3C",
    "O": "#D63D45",
    "N": "#3268BA",
    "S": "#E2C33B",
    "P": "#DB8738",
    "H": "#EEEEEE"
}


def add_sphere(
    plotter,
    center,
    radius,
    color,
    opacity=1.0
):

    mesh = pv.Sphere(
        center=center,
        radius=radius,
        theta_resolution=32,
        phi_resolution=32
    )

    return plotter.add_mesh(
        mesh,
        color=color,
        opacity=opacity,
        smooth_shading=True,
        ambient=0.25,
        diffuse=0.75,
        specular=0.30,
        specular_power=28
    )


def add_cylinder(
    plotter,
    start,
    end,
    radius=0.10,
    color="#999999",
    opacity=1.0
):

    start = np.asarray(start, dtype=float)

    end = np.asarray(end, dtype=float)

    vector = end - start

    length = float(
        np.linalg.norm(vector)
    )

    if length <= 1e-8:

        return None

    mesh = pv.Cylinder(
        center=(start + end) / 2,
        direction=vector / length,
        radius=radius,
        height=length,
        resolution=24,
        capping=True
    )

    return plotter.add_mesh(
        mesh,
        color=color,
        opacity=opacity,
        smooth_shading=True,
        ambient=0.25,
        diffuse=0.75,
        specular=0.25
    )


def add_split_bond(
    plotter,
    start,
    end,
    color_start,
    color_end,
    radius=0.10
):

    start = np.asarray(start, dtype=float)

    end = np.asarray(end, dtype=float)

    midpoint = (start + end) / 2

    add_cylinder(
        plotter,
        start,
        midpoint,
        radius=radius,
        color=color_start
    )

    add_cylinder(
        plotter,
        midpoint,
        end,
        radius=radius,
        color=color_end
    )


def bond_perpendicular(
    mol,
    xyz,
    i,
    j
):

    direction = xyz[j] - xyz[i]

    direction /= np.linalg.norm(direction)

    for neighbor in (
        mol.GetAtomWithIdx(i).GetNeighbors()
    ):

        k = neighbor.GetIdx()

        if k == j:
            continue

        candidate = xyz[k] - xyz[i]

        perpendicular = (
            candidate
            - np.dot(candidate, direction)
            * direction
        )

        norm = np.linalg.norm(perpendicular)

        if norm > 1e-8:

            return perpendicular / norm

    axis = np.eye(3)[
        np.argmin(np.abs(direction))
    ]

    perpendicular = np.cross(
        direction,
        axis
    )

    return (
        perpendicular
        / np.linalg.norm(perpendicular)
    )


def add_ligand(
    plotter,
    mol,
    xyz,
    atom_radius=0.27,
    bond_radius=0.10
):

    for atom in mol.GetAtoms():

        index = atom.GetIdx()

        element = atom.GetSymbol().upper()

        add_sphere(
            plotter,
            xyz[index],
            radius=atom_radius,
            color=ELEMENT_COLORS.get(
                element,
                "#888888"
            )
        )

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()

        j = bond.GetEndAtomIdx()

        color_i = ELEMENT_COLORS.get(
            mol.GetAtomWithIdx(i)
            .GetSymbol().upper(),
            "#888888"
        )

        color_j = ELEMENT_COLORS.get(
            mol.GetAtomWithIdx(j)
            .GetSymbol().upper(),
            "#888888"
        )

        order = bond.GetBondTypeAsDouble()

        if order in (2.0, 3.0):

            perpendicular = bond_perpendicular(
                mol,
                xyz,
                i,
                j
            )

            offsets = (
                [-0.12, 0.12]
                if order == 2.0
                else [-0.18, 0.0, 0.18]
            )

            for offset in offsets:

                shift = perpendicular * offset

                add_split_bond(
                    plotter,
                    xyz[i] + shift,
                    xyz[j] + shift,
                    color_i,
                    color_j,
                    radius=bond_radius * 0.70
                )

        else:

            add_split_bond(
                plotter,
                xyz[i],
                xyz[j],
                color_i,
                color_j,
                radius=bond_radius
            )


def add_dashed_cylinder(
    plotter,
    start,
    end,
    color,
    radius=0.055,
    dash_length=0.22,
    gap_length=0.13
):

    if dash_length <= 0 or gap_length < 0:

        raise ValueError(
            "Invalid dash geometry"
        )

    start = np.asarray(start, dtype=float)

    end = np.asarray(end, dtype=float)

    vector = end - start

    length = np.linalg.norm(vector)

    if length <= 1e-8:

        return

    direction = vector / length

    position = 0.0

    while position < length:

        segment_end = min(
            position + dash_length,
            length
        )

        add_cylinder(
            plotter,
            start + direction * position,
            start + direction * segment_end,
            radius=radius,
            color=color
        )

        position += (
            dash_length + gap_length
        )
