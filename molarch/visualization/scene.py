
import numpy as np
import pyvista as pv

from .structure import (
    atom_coordinates,
    group_residues,
    select_pocket
)

from .surfaces import molecular_surface

from .backbone import (
    build_backbone,
    add_backbone
)

from .primitives import (
    add_ligand,
    add_sphere
)


def configure_camera(
    plotter,
    ligand_xyz,
    pocket_xyz,
    window_size
):

    center = ligand_xyz.mean(axis=0)

    _, _, vh = np.linalg.svd(
        ligand_xyz - center,
        full_matrices=False
    )

    view = vh[2].copy()

    up = vh[1].copy()

    for vector in (view, up):

        dominant = np.argmax(
            np.abs(vector)
        )

        if vector[dominant] < 0:

            vector *= -1

    right = np.cross(up, view)

    right /= np.linalg.norm(right)

    up = np.cross(view, right)

    up /= np.linalg.norm(up)

    points = np.vstack([
        ligand_xyz,
        pocket_xyz
    ])

    horizontal = points @ right

    vertical = points @ up

    depth = points @ view

    center = (
        right * (
            horizontal.min()
            + horizontal.max()
        ) / 2
        + up * (
            vertical.min()
            + vertical.max()
        ) / 2
        + view * (
            depth.min()
            + depth.max()
        ) / 2
    )

    aspect = (
        window_size[0] / window_size[1]
    )

    half_width = (
        horizontal.max()
        - horizontal.min()
    ) / 2

    half_height = (
        vertical.max()
        - vertical.min()
    ) / 2

    scale = max(
        half_height,
        half_width / aspect
    ) * 1.20

    distance = max(
        40.0,
        scale * 6.0
    )

    plotter.camera_position = [
        tuple(center + view * distance),
        tuple(center),
        tuple(up)
    ]

    plotter.enable_parallel_projection()

    plotter.camera.parallel_scale = float(
        scale
    )

    plotter.reset_camera_clipping_range()


def build_structural_scene(
    protein_atoms,
    ligand,
    ligand_xyz,
    window_size=(4800, 3600),
    pocket_cutoff=6.0,
    contact_cutoff=4.0,
    surface_spacing=0.30
):

    pocket = select_pocket(
        protein_atoms,
        ligand_xyz,
        cutoff=pocket_cutoff
    )

    contact_residues = select_pocket(
        protein_atoms,
        ligand_xyz,
        cutoff=contact_cutoff,
        whole_residues=True
    )

    residues = group_residues(
        contact_residues
    )

    print(
        f"[INFO] Protein heavy atoms: "
        f"{len(protein_atoms)}"
    )

    print(
        f"[INFO] Pocket heavy atoms: "
        f"{len(pocket)}"
    )

    print(
        f"[INFO] Nearby residues: "
        f"{len(residues)}"
    )

    print(
        "[RUNNING] Protein pocket surface"
    )

    surface = molecular_surface(
        pocket,
        spacing=surface_spacing,
        smoothing_A=0.35
    )

    print(
        "[RUNNING] Protein backbone geometry"
    )

    backbone = build_backbone(
        protein_atoms,
        tube_radius=0.24
    )

    plotter = pv.Plotter(
        off_screen=True,
        window_size=window_size
    )

    try:

        plotter.set_background("white")

        plotter.enable_anti_aliasing("fxaa")

        add_backbone(
            plotter,
            backbone,
            color="#7396B5",
            opacity=0.85
        )

        plotter.add_mesh(
            surface,
            color="#8CB7D9",
            opacity=0.16,
            smooth_shading=True,
            ambient=0.30,
            diffuse=0.75,
            show_scalar_bar=False
        )

        plotter.add_mesh(
            surface,
            style="wireframe",
            color="#426F9C",
            opacity=0.30,
            line_width=0.7,
            show_scalar_bar=False
        )

        add_ligand(
            plotter,
            ligand,
            ligand_xyz,
            atom_radius=0.27,
            bond_radius=0.105
        )

        label_points = []

        labels = []

        for residue_atoms in residues.values():

            ca = next(
                (
                    atom
                    for atom in residue_atoms
                    if atom.name == "CA"
                ),
                None
            )

            if ca is not None:

                position = np.asarray(ca.xyz)

            else:

                position = atom_coordinates(
                    residue_atoms
                ).mean(axis=0)

            add_sphere(
                plotter,
                position,
                radius=0.18,
                color="#4D6478"
            )

            label_points.append(position)

            labels.append(
                residue_atoms[0].label
            )

        if label_points:

            plotter.add_point_labels(
                np.asarray(label_points),
                labels,
                font_size=18,
                text_color="#263746",
                point_size=0,
                show_points=False,
                shape=None,
                always_visible=False
            )

        plotter.hide_axes()

        configure_camera(
            plotter,
            ligand_xyz,
            np.asarray(surface.points),
            window_size
        )

    except Exception:

        plotter.close()

        raise

    report = {
        "protein_heavy_atoms": int(
            len(protein_atoms)
        ),
        "protein_residues": int(
            len(group_residues(protein_atoms))
        ),
        "pocket_heavy_atoms": int(
            len(pocket)
        ),
        "pocket_cutoff_A": float(
            pocket_cutoff
        ),
        "contact_cutoff_A": float(
            contact_cutoff
        ),
        "nearby_residue_count": int(
            len(residues)
        ),
        "nearby_residues": labels,
        "backbone_segments": int(
            len(backbone)
        ),
        "surface_vertices": int(
            surface.n_points
        ),
        "surface_faces": int(
            surface.n_cells
        ),
        "surface_spacing_A": float(
            surface_spacing
        ),
        "surface_type": (
            "Smoothed protein atomic "
            "occupancy envelope"
        ),
        "is_protein_pocket_surface": True,
        "secondary_structure_assigned": False,
        "chemical_interactions_rendered": False,
        "sidechain_bonds_rendered": False
    }

    return plotter, surface, report
