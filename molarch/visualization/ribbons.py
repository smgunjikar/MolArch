
import numpy as np
import pyvista as pv

from .structure import get_backbone_segments
from .secondary import simplify_assignment


RIBBON_COLORS = {
    "H": "#628DAF",
    "E": "#87AFC8",
    "C": "#A0B7C8",
    "NA": "#B8B8B8"
}


def normalize(vector):

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if norm <= 1e-10:
        raise ValueError("Degenerate vector")

    return vector / norm


def split_secondary_segments(
    protein_atoms,
    assignments
):

    groups = []

    for segment in get_backbone_segments(
        protein_atoms
    ):

        start = 0

        codes = [
            simplify_assignment(
                assignments.get(
                    atom.residue_key,
                    "NA"
                )
            )
            for atom in segment
        ]

        for index in range(1, len(segment) + 1):

            boundary = (
                index == len(segment)
                or codes[index] != codes[start]
            )

            if not boundary:
                continue

            left = max(0, start - 1)

            right = min(
                len(segment),
                index + 1
            )

            atoms = segment[left:right]

            if len(atoms) >= 2:

                groups.append({
                    "code": codes[start],
                    "atoms": atoms,
                    "assigned_count": index - start
                })

            start = index

    return groups


def interpolate_path(xyz):

    if len(xyz) == 2:

        return np.asarray(
            pv.Line(
                xyz[0],
                xyz[1],
                resolution=12
            ).points
        )

    spline = pv.Spline(
        xyz,
        n_points=max(24, len(xyz) * 12)
    )

    return np.asarray(spline.points)


def transport_frames(points):

    tangents = np.gradient(
        points,
        axis=0
    )

    tangents = np.asarray([
        normalize(t)
        for t in tangents
    ])

    normals = []

    axis = np.eye(3)[
        np.argmin(
            np.abs(tangents[0])
        )
    ]

    previous = normalize(
        np.cross(tangents[0], axis)
    )

    for tangent in tangents:

        candidate = (
            previous
            - np.dot(previous, tangent)
            * tangent
        )

        if np.linalg.norm(candidate) < 1e-8:

            axis = np.eye(3)[
                np.argmin(np.abs(tangent))
            ]

            candidate = np.cross(
                tangent,
                axis
            )

        normal = normalize(candidate)

        normals.append(normal)

        previous = normal

    normals = np.asarray(normals)

    binormals = np.asarray([
        normalize(np.cross(t, n))
        for t, n in zip(tangents, normals)
    ])

    return normals, binormals


def solid_ribbon(
    points,
    widths,
    thickness=0.16
):

    normals, binormals = transport_frames(
        points
    )

    vertices = []

    for i, center in enumerate(points):

        half_width = widths[i] / 2

        half_thickness = thickness / 2

        n = normals[i] * half_width

        b = binormals[i] * half_thickness

        vertices.extend([
            center + n + b,
            center - n + b,
            center - n - b,
            center + n - b
        ])

    faces = []

    for i in range(len(points) - 1):

        for j in range(4):

            k = (j + 1) % 4

            faces.extend([
                4,
                i * 4 + j,
                i * 4 + k,
                (i + 1) * 4 + k,
                (i + 1) * 4 + j
            ])

    faces.extend([4, 3, 2, 1, 0])

    last = (len(points) - 1) * 4

    faces.extend([
        4,
        last,
        last + 1,
        last + 2,
        last + 3
    ])

    mesh = pv.PolyData(
        np.asarray(vertices),
        np.asarray(faces)
    )

    return (
        mesh.triangulate()
        .clean()
        .compute_normals(
            consistent_normals=True,
            auto_orient_normals=True
        )
    )


def build_secondary_ribbons(
    protein_atoms,
    assignments
):

    groups = split_secondary_segments(
        protein_atoms,
        assignments
    )

    meshes = []

    for group in groups:

        xyz = np.asarray([
            atom.xyz
            for atom in group["atoms"]
        ])

        code = group["code"]

        points = interpolate_path(xyz)

        count = len(points)

        if (
            code == "H"
            and group["assigned_count"] >= 3
        ):

            widths = np.full(count, 0.85)

            mesh = solid_ribbon(
                points,
                widths,
                thickness=0.18
            )

            style = "helix_ribbon"

        elif (
            code == "E"
            and group["assigned_count"] >= 2
        ):

            widths = np.full(count, 0.85)

            arrow_start = int(count * 0.72)

            widths[arrow_start:] = np.linspace(
                1.45,
                0.03,
                count - arrow_start
            )

            mesh = solid_ribbon(
                points,
                widths,
                thickness=0.15
            )

            style = "strand_arrow"

        else:

            line = pv.lines_from_points(
                points
            )

            mesh = line.tube(
                radius=0.12,
                n_sides=20,
                capping=True
            )

            style = "loop_tube"

        if not np.isfinite(mesh.points).all():

            raise RuntimeError(
                "Non-finite ribbon geometry"
            )

        meshes.append({
            "mesh": mesh,
            "code": code,
            "style": style,
            "assigned_count": group[
                "assigned_count"
            ]
        })

    if not meshes:

        raise RuntimeError(
            "No secondary geometry generated"
        )

    return meshes


def add_secondary_ribbons(
    plotter,
    ribbons,
    opacity=0.90
):

    actors = []

    for index, ribbon in enumerate(ribbons):

        actor = plotter.add_mesh(
            ribbon["mesh"],
            name=f"secondary_{index}",
            color=RIBBON_COLORS[
                ribbon["code"]
            ],
            opacity=opacity,
            smooth_shading=True,
            ambient=0.25,
            diffuse=0.75,
            specular=0.30,
            specular_power=24,
            show_scalar_bar=False
        )

        actors.append(actor)

    return actors
