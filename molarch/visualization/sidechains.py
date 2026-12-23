
import numpy as np
import mdtraj as md
import pyvista as pv

from scipy.spatial import cKDTree


BACKBONE_NAMES = {
    "N", "CA", "C", "O", "OXT"
}

ELEMENT_COLORS = {
    "C": "#8197A8",
    "N": "#3268BA",
    "O": "#D63D45",
    "S": "#E2C33B",
    "P": "#DB8738"
}


def build_residue_topology(
    protein_path,
    protein_atoms,
    selected_residues
):

    trajectory = md.load_pdb(
        str(protein_path)
    )

    if trajectory.n_frames != 1:
        raise ValueError(
            "Expected one protein structure"
        )

    source_xyz = np.asarray([
        atom.xyz for atom in protein_atoms
    ], dtype=float)

    tree = cKDTree(source_xyz)

    mapped = {}

    errors = []

    for atom in trajectory.topology.atoms:

        if atom.element is None:
            continue

        if atom.element.symbol.upper() == "H":
            continue

        xyz = trajectory.xyz[
            0, atom.index
        ] * 10.0

        matches = tree.query_ball_point(
            xyz,
            r=0.01
        )

        matches = [
            i for i in matches
            if protein_atoms[i].name == atom.name
            and protein_atoms[i].residue_number
            == atom.residue.resSeq
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Ambiguous atom mapping: {atom}"
            )

        index = matches[0]

        mapped[atom.index] = index

        errors.append(float(
            np.linalg.norm(
                source_xyz[index] - xyz
            )
        ))

    if len(set(mapped.values())) != len(mapped):
        raise RuntimeError(
            "Duplicate protein atom mapping"
        )

    selected = set(selected_residues)

    selected_indices = {
        i for i, atom in enumerate(protein_atoms)
        if atom.residue_key in selected
        and atom.element.upper() != "H"
    }

    if not selected_indices.issubset(
        set(mapped.values())
    ):
        raise RuntimeError(
            "Incomplete selected atom mapping"
        )

    bonds = []

    rejected = []

    for bond in trajectory.topology.bonds:

        a, b = bond

        if a.index not in mapped:
            continue

        if b.index not in mapped:
            continue

        i = mapped[a.index]

        j = mapped[b.index]

        if i not in selected_indices:
            continue

        if j not in selected_indices:
            continue

        atom_a = protein_atoms[i]

        atom_b = protein_atoms[j]

        if atom_a.residue_key != atom_b.residue_key:
            continue

        distance = float(
            np.linalg.norm(
                source_xyz[i] - source_xyz[j]
            )
        )

        if not 0.8 <= distance <= 2.3:

            rejected.append({
                "atom_a": atom_a.name,
                "atom_b": atom_b.name,
                "residue": atom_a.label,
                "distance_A": distance
            })

            continue

        bonds.append({
            "i": i,
            "j": j,
            "distance_A": distance
        })

    report = {
        "topology_source": "MDTraj",
        "mapped_heavy_atoms": len(mapped),
        "max_mapping_error_A": max(
            errors,
            default=0.0
        ),
        "selected_residues": len(selected),
        "selected_heavy_atoms": len(
            selected_indices
        ),
        "residue_bonds": len(bonds),
        "rejected_bonds": rejected,
        "bond_orders_validated": False
    }

    return {
        "indices": sorted(selected_indices),
        "bonds": bonds,
        "report": report
    }


def add_cylinder(
    plotter,
    start,
    end,
    color,
    radius=0.085
):

    start = np.asarray(start, dtype=float)

    end = np.asarray(end, dtype=float)

    vector = end - start

    length = np.linalg.norm(vector)

    if length <= 1e-8:
        return

    mesh = pv.Cylinder(
        center=(start + end) / 2,
        direction=vector / length,
        radius=radius,
        height=length,
        resolution=24,
        capping=True
    )

    plotter.add_mesh(
        mesh,
        color=color,
        smooth_shading=True,
        specular=0.25,
        show_scalar_bar=False
    )


def add_residue_sidechains(
    plotter,
    protein_atoms,
    topology,
    include_backbone=True
):

    visible = set()

    for index in topology["indices"]:

        atom = protein_atoms[index]

        if (
            not include_backbone
            and atom.name in BACKBONE_NAMES
            and atom.name != "CA"
        ):
            continue

        visible.add(index)

        color = ELEMENT_COLORS.get(
            atom.element.upper(),
            "#AAAAAA"
        )

        mesh = pv.Sphere(
            center=atom.xyz,
            radius=0.21,
            theta_resolution=24,
            phi_resolution=24
        )

        plotter.add_mesh(
            mesh,
            color=color,
            smooth_shading=True,
            ambient=0.25,
            specular=0.25,
            show_scalar_bar=False
        )

    rendered_bonds = 0

    for bond in topology["bonds"]:

        i, j = bond["i"], bond["j"]

        if i not in visible or j not in visible:
            continue

        a = protein_atoms[i]

        b = protein_atoms[j]

        start = np.asarray(a.xyz)

        end = np.asarray(b.xyz)

        midpoint = (start + end) / 2

        add_cylinder(
            plotter,
            start,
            midpoint,
            ELEMENT_COLORS.get(
                a.element.upper(),
                "#AAAAAA"
            )
        )

        add_cylinder(
            plotter,
            midpoint,
            end,
            ELEMENT_COLORS.get(
                b.element.upper(),
                "#AAAAAA"
            )
        )

        rendered_bonds += 1

    return {
        "rendered_atoms": len(visible),
        "rendered_bonds": rendered_bonds
    }
