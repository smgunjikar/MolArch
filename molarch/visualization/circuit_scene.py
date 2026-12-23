
"""
MolArch MIC V3 spatial scene engine.
"""

import numpy as np
import pyvista as pv

from molarch.visualization.circuit_3d import (
    require,
    as_xyz,
)

from molarch.visualization.structure import (
    group_residues,
)

from molarch.visualization.primitives import (
    add_ligand,
    add_sphere,
    add_cylinder,
)

from molarch.visualization.sidechains import (
    build_residue_topology,
    add_residue_sidechains,
)

from molarch.visualization.interaction_rendering import (
    dashed_tube,
)

from molarch.visualization.secondary import (
    assign_secondary_structure,
)

from molarch.visualization.ribbons import (
    build_secondary_ribbons,
    add_secondary_ribbons,
)


COLORS = {
    "hydrogen_bond": "#32965D",
    "hydrophobic": "#D39B32",
    "large_overlap": "#D94848",
    "overlap_warning": "#E88B32",
    "vdw": "#8197A8",
    "angle": "#527A68",
    "hydrogen": "#EEEEEE",
}


def angle_arc(
    donor,
    hydrogen,
    acceptor,
    radius=0.55,
    samples=48,
):

    donor = as_xyz(donor)
    hydrogen = as_xyz(hydrogen)
    acceptor = as_xyz(acceptor)

    u = donor - hydrogen
    v = acceptor - hydrogen

    require(
        np.linalg.norm(u) > 1e-12
        and np.linalg.norm(v) > 1e-12,
        "Undefined angle arc",
    )

    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)

    cosine = np.clip(
        np.dot(u, v),
        -1.0,
        1.0,
    )

    theta = np.arccos(cosine)

    perpendicular = v - cosine * u

    length = np.linalg.norm(perpendicular)

    if length < 1e-10:

        # A linear angle has no unique plane.
        # Omit the arc instead of inventing one.

        return None

    perpendicular /= length

    t = np.linspace(
        0.0,
        theta,
        samples,
    )

    points = (
        hydrogen
        + radius * (
            np.cos(t)[:, None] * u
            + np.sin(t)[:, None] * perpendicular
        )
    )

    return pv.lines_from_points(
        points,
        close=False,
    ).tube(
        radius=0.018,
        n_sides=12,
    )


def add_dashed_interaction(
    plotter,
    start,
    end,
    color,
    name,
    radius=0.045,
):

    mesh = dashed_tube(
        start,
        end,
        radius=radius,
        dash_length=0.20,
        gap_length=0.12,
    )

    require(
        mesh.n_points > 0,
        f"Empty interaction mesh: {name}",
    )

    plotter.add_mesh(
        mesh,
        color=color,
        smooth_shading=True,
        name=name,
    )


def add_hydrogen_geometry(
    plotter,
    row,
    show_angle=True,
    draw_donor_hydrogen=True,
):

    require(
        row["hydrogen_geometry_verified"],
        "Explicit hydrogen geometry not verified",
    )

    donor = as_xyz(row["donor_xyz"])
    hydrogen = as_xyz(row["hydrogen_xyz"])
    acceptor = as_xyz(row["acceptor_xyz"])

    interaction_id = row["interaction_id"]

    if draw_donor_hydrogen:

        add_sphere(
            plotter,
            hydrogen,
            radius=0.15,
            color=COLORS["hydrogen"],
        )

        add_cylinder(
            plotter,
            donor,
            hydrogen,
            radius=0.065,
            color="#A5ADB5",
        )

    add_dashed_interaction(
        plotter,
        hydrogen,
        acceptor,
        COLORS["hydrogen_bond"],
        name=f"{interaction_id}_HA",
        radius=0.055,
    )

    arc_rendered = False

    if show_angle:

        arc = angle_arc(
            donor,
            hydrogen,
            acceptor,
        )

        if arc is not None:

            plotter.add_mesh(
                arc,
                color=COLORS["angle"],
                name=f"{interaction_id}_angle",
            )

            arc_rendered = True

    geometry = row["hydrogen_geometry"]

    label = (
        f"{interaction_id}\n"
        f"H...A {geometry['hydrogen_acceptor_distance_A']:.2f} A\n"
        f"D-H...A {geometry['DHA_angle_deg']:.1f} deg"
    )

    return {
        "interaction_id": interaction_id,
        "type": row["interaction_type"],
        "label": label,
        "label_xyz": (
            (hydrogen + acceptor) / 2
        ).tolist(),
        "rendered_segment": "hydrogen_acceptor",
        "angle_arc_rendered": arc_rendered,
        "hydrogen_xyz": hydrogen.tolist(),
        "donor_xyz": donor.tolist(),
        "acceptor_xyz": acceptor.tolist(),
    }


def add_heavy_atom_interaction(plotter, row):

    interaction_type = row["interaction_type"]

    if interaction_type == "Hydrophobic":

        color = COLORS["hydrophobic"]

        label = (
            f"{row['interaction_id']}\n"
            f"{row['distance_A']:.2f} A"
        )

    elif interaction_type == "geometric_overlap":

        color = (
            COLORS["large_overlap"]
            if row.get("severity") == "large_overlap"
            else COLORS["overlap_warning"]
        )

        label = (
            f"{row['interaction_id']}\n"
            f"Overlap {row['overlap_A']:.2f} A"
        )

    elif interaction_type == "VdWContact":

        color = COLORS["vdw"]

        label = (
            f"{row['interaction_id']}\n"
            f"{row['distance_A']:.2f} A"
        )

    else:

        raise RuntimeError(
            f"Unsupported interaction: {interaction_type}"
        )

    add_dashed_interaction(
        plotter,
        row["ligand_xyz"],
        row["protein_xyz"],
        color,
        name=row["interaction_id"],
    )

    return {
        "interaction_id": row["interaction_id"],
        "type": interaction_type,
        "label": label,
        "label_xyz": row["midpoint_xyz"],
        "rendered_segment": "heavy_atom_pair",
        "angle_arc_rendered": False,
    }


def build_mic_scene(
    plotter,
    scene,
    records,
    show_context=False,
    show_sterics=True,
    show_labels=False,
    show_angle=True,
):

    mol = scene["mol"]
    ligand_xyz = scene["ligand_xyz"]
    protein_atoms = scene["protein_atoms"]

    selected = [
        row for row in records
        if show_sterics
        or row["interaction_type"]
        != "geometric_overlap"
    ]

    residue_keys = {
        tuple(row["residue_key"])
        for row in selected
    }

    residues = group_residues(protein_atoms)

    selected_residues = {
        key: residues[key]
        for key in residue_keys
    }

    visible_xyz = [ligand_xyz]

    topology = None
    sidechain_report = None

    if selected_residues:

        topology = build_residue_topology(
            scene["protein_path"],
            protein_atoms,
            selected_residues.keys(),
        )

        require(
            not topology["report"]["rejected_bonds"],
            "Rejected residue topology bonds",
        )

        sidechain_report = add_residue_sidechains(
            plotter,
            protein_atoms,
            topology,
            include_backbone=True,
        )

        for atoms in selected_residues.values():

            visible_xyz.append(
                np.asarray([
                    atom.xyz for atom in atoms
                ])
            )

    add_ligand(
        plotter,
        mol,
        ligand_xyz,
        atom_radius=0.28,
        bond_radius=0.10,
    )

    ribbon_count = 0

    if show_context:

        assignments, secondary_report = (
            assign_secondary_structure(
                scene["protein_path"]
            )
        )

        ribbons = build_secondary_ribbons(
            protein_atoms,
            assignments,
        )

        add_secondary_ribbons(
            plotter,
            ribbons,
            opacity=0.18,
        )

        ribbon_count = len(ribbons)

    rendered = []
    drawn_hydrogens = set()

    for row in selected:

        if row["interaction_type"] in {
            "HBAcceptor",
            "HBDonor",
        }:

            hydrogen_key = (
                row["hydrogen_side"],
                row["hydrogen_index"],
            )

            result = add_hydrogen_geometry(
                plotter,
                row,
                show_angle=show_angle,
                draw_donor_hydrogen=(
                    hydrogen_key
                    not in drawn_hydrogens
                ),
            )

            drawn_hydrogens.add(hydrogen_key)

            visible_xyz.append(
                np.asarray([
                    row["hydrogen_xyz"]
                ])
            )

        else:

            result = add_heavy_atom_interaction(
                plotter,
                row,
            )

        rendered.append(result)

    if show_labels and rendered:

        plotter.add_point_labels(
            np.asarray([
                row["label_xyz"]
                for row in rendered
            ]),
            [
                row["label"]
                for row in rendered
            ],
            font_size=14,
            text_color="#253746",
            point_size=0,
            shape_color="white",
            shape_opacity=0.85,
            always_visible=True,
            name="mic_interaction_labels",
        )

    require(
        len(rendered) == len(selected),
        "Interaction rendering incomplete",
    )

    return {
        "status": "PASS_MIC_V3_SCENE",
        "visible_xyz": np.vstack(visible_xyz),
        "rendered_records": len(rendered),
        "rendered_interactions": rendered,
        "residue_count": len(selected_residues),
        "explicit_hydrogens": len(drawn_hydrogens),
        "ribbon_count": ribbon_count,
        "sterics_visible": show_sterics,
        "context_visible": show_context,
        "labels_visible": show_labels,
        "sidechain_report": sidechain_report,
    }
