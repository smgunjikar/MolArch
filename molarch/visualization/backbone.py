
import numpy as np
import pyvista as pv

from .structure import get_backbone_segments


def build_backbone(
    protein_atoms,
    tube_radius=0.23,
    samples_per_residue=12
):

    segments = get_backbone_segments(
        protein_atoms
    )

    meshes = []

    for segment in segments:

        xyz = np.asarray(
            [atom.xyz for atom in segment],
            dtype=float
        )

        if len(xyz) == 2:

            curve = pv.Line(
                xyz[0],
                xyz[1]
            )

        else:

            curve = pv.Spline(
                xyz,
                n_points=max(
                    len(xyz) * samples_per_residue,
                    20
                )
            )

        mesh = curve.tube(
            radius=tube_radius,
            n_sides=24,
            capping=True
        )

        meshes.append(mesh)

    if not meshes:

        raise RuntimeError(
            "No valid backbone segments"
        )

    return meshes


def add_backbone(
    plotter,
    meshes,
    color="#789BB7",
    opacity=0.85
):

    actors = []

    for mesh in meshes:

        actor = plotter.add_mesh(
            mesh,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            ambient=0.25,
            diffuse=0.75,
            specular=0.25,
            specular_power=24,
            show_scalar_bar=False
        )

        actors.append(actor)

    return actors
