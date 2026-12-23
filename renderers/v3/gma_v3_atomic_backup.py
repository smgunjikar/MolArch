
from pathlib import Path

import argparse
import json
import sys

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from molarch.visualization.structure import (
    resolve_complex,
    load_protein_atoms,
    load_ligand,
    select_pocket,
    group_residues
)

from molarch.visualization.surfaces import (
    molecular_surface
)

from molarch.visualization.secondary import (
    assign_secondary_structure
)

from molarch.visualization.ribbons import (
    build_secondary_ribbons,
    add_secondary_ribbons
)

from molarch.visualization.composition import (
    configure_molecular_camera,
    simplify_display_surface
)

from molarch.visualization.primitives import (
    add_ligand
)

from molarch.visualization.sidechains import (
    build_residue_topology,
    add_residue_sidechains,
    add_cylinder
)

from molarch.visualization.sterics import (
    calculate_steric_overlaps
)

from molarch.visualization.export import (
    capture_plotter,
    export_image_bundle,
    write_json_report,
    unique_run_id
)


def dashed_connection(
    plotter,
    start,
    end,
    color,
    radius=0.055,
    dash_length=0.22,
    gap_length=0.14
):

    start = np.asarray(start, dtype=float)

    end = np.asarray(end, dtype=float)

    vector = end - start

    length = np.linalg.norm(vector)

    if length <= 1e-8:
        return

    direction = vector / length

    position = 0.0

    while position < length:

        a = start + direction * position

        b = start + direction * min(
            position + dash_length,
            length
        )

        add_cylinder(
            plotter,
            a,
            b,
            color,
            radius=radius
        )

        position += dash_length + gap_length


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default="1AAP"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "surface",
            "mesh",
            "atomic"
        ],
        default="surface"
    )

    parser.add_argument(
        "--preview",
        action="store_true"
    )

    parser.add_argument(
        "--sterics",
        action="store_true"
    )

    parser.add_argument(
        "--azimuth",
        type=float,
        default=45.0
    )

    parser.add_argument(
        "--elevation",
        type=float,
        default=25.0
    )

    parser.add_argument(
        "--max-warnings",
        type=int,
        default=6
    )

    args = parser.parse_args()

    if args.max_warnings < 0:
        parser.error(
            "--max-warnings must be nonnegative"
        )

    stem, protein_path, ligand_path = (
        resolve_complex(ROOT, args.only)
    )

    atoms = load_protein_atoms(
        protein_path
    )

    ligand, ligand_xyz = load_ligand(
        ligand_path
    )

    original_xyz = ligand_xyz.copy()

    print("[RUNNING] Secondary structure")

    assignments, secondary_report = (
        assign_secondary_structure(
            protein_path
        )
    )

    ribbons = build_secondary_ribbons(
        atoms,
        assignments
    )

    pocket = select_pocket(
        atoms,
        ligand_xyz,
        cutoff=6.0
    )

    nearby = select_pocket(
        atoms,
        ligand_xyz,
        cutoff=4.0,
        whole_residues=True
    )

    residues = group_residues(nearby)

    print("[RUNNING] Residue topology")

    topology = build_residue_topology(
        protein_path,
        atoms,
        residues.keys()
    )

    if topology["report"]["rejected_bonds"]:

        raise RuntimeError(
            "Residue topology requires review"
        )

    print("[RUNNING] Steric geometry")

    overlaps, steric_report = (
        calculate_steric_overlaps(
            atoms,
            ligand
        )
    )

    surface = None

    display_surface = None

    if args.mode != "atomic":

        print("[RUNNING] Pocket envelope")

        surface = molecular_surface(
            pocket,
            spacing=0.30,
            smoothing_A=0.35
        )

        display_surface = (
            simplify_display_surface(
                surface,
                reduction=0.75
            )
        )

    size = (
        (1600, 1200)
        if args.preview
        else (4800, 3600)
    )

    plotter = pv.Plotter(
        off_screen=True,
        window_size=size
    )

    visible = [ligand_xyz]

    displayed_warnings = []

    try:

        plotter.set_background("white")

        plotter.enable_anti_aliasing("fxaa")

        add_secondary_ribbons(
            plotter,
            ribbons,
            opacity=0.32
        )

        visible.extend([
            np.asarray(ribbon["mesh"].points)
            for ribbon in ribbons
        ])

        if args.mode == "surface":

            plotter.add_mesh(
                surface,
                name="pocket_surface",
                color="#A4C6DC",
                opacity=0.16,
                smooth_shading=True,
                ambient=0.30,
                diffuse=0.70,
                specular=0.20,
                show_scalar_bar=False
            )

        elif args.mode == "mesh":

            plotter.add_mesh(
                surface,
                name="pocket_surface",
                color="#A4C6DC",
                opacity=0.07,
                smooth_shading=True,
                show_scalar_bar=False
            )

            plotter.add_mesh(
                display_surface,
                name="pocket_wireframe",
                style="wireframe",
                color="#7195B2",
                opacity=0.23,
                line_width=0.7,
                show_scalar_bar=False
            )

        if surface is not None:

            visible.append(
                np.asarray(surface.points)
            )

        print("[RUNNING] Residue side chains")

        sidechain_report = (
            add_residue_sidechains(
                plotter,
                atoms,
                topology,
                include_backbone=True
            )
        )

        visible.append(np.asarray([
            atoms[i].xyz
            for i in topology["indices"]
        ]))

        add_ligand(
            plotter,
            ligand,
            ligand_xyz,
            atom_radius=0.31,
            bond_radius=0.12
        )

        label_points = []

        labels = []

        ligand_center = ligand_xyz.mean(
            axis=0
        )

        for group in residues.values():

            xyz = np.asarray([
                atom.xyz for atom in group
            ])

            center = xyz.mean(axis=0)

            direction = center - ligand_center

            norm = np.linalg.norm(direction)

            if norm < 1e-8:

                direction = np.array([
                    0.0, 1.0, 0.0
                ])

            else:

                direction /= norm

            anchor = center + direction * 1.5

            label_points.append(anchor)

            labels.append(group[0].label)

            add_cylinder(
                plotter,
                center,
                anchor,
                "#A0A9B0",
                radius=0.018
            )

        if label_points:

            label_points = np.asarray(
                label_points
            )

            plotter.add_point_labels(
                label_points,
                labels,
                font_size=(
                    24 if args.preview else 64
                ),
                text_color="#253746",
                show_points=False,
                shape="rounded_rect",
                shape_color="white",
                shape_opacity=0.90,
                always_visible=True
            )

            visible.append(label_points)

        if args.sterics:

            selected_keys = set(residues.keys())

            candidates = [
                row for row in overlaps
                if tuple(row["residue_key"])
                in selected_keys
            ]

            displayed_warnings = candidates[
                :args.max_warnings
            ]

            for record in displayed_warnings:

                dashed_connection(
                    plotter,
                    record["ligand_xyz"],
                    record["protein_xyz"],
                    color="#D94848",
                    radius=0.065
                )

        legend = [
            ["Protein ribbons", "#628DAF"],
            ["Residue carbon", "#8197A8"],
            ["Ligand carbon", "#C89B3C"],
            ["Oxygen", "#D63D45"],
            ["Nitrogen", "#3268BA"]
        ]

        if args.sterics:

            legend.append([
                "Geometric overlap",
                "#D94848"
            ])

        plotter.add_legend(
            legend,
            bcolor="white",
            border=False,
            size=(0.20, 0.17),
            loc="upper right"
        )

        plotter.hide_axes()

        camera_report = (
            configure_molecular_camera(
                plotter,
                ligand_xyz,
                np.vstack(visible),
                size,
                padding=1.20,
                azimuth=args.azimuth,
                elevation=args.elevation
            )
        )

        print("[RUNNING] GMA V3 rendering")

        pixels, capture_report = (
            capture_plotter(
                plotter,
                expected_size=size
            )
        )

    finally:

        plotter.close()

    displacement = float(
        np.max(
            np.linalg.norm(
                ligand.GetConformer()
                .GetPositions()
                - original_xyz,
                axis=1
            )
        )
    )

    if displacement > 1e-6:

        raise RuntimeError(
            "Ligand coordinates changed"
        )

    output = (
        ROOT / "outputs" / "figures"
        / "gma_v3"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    basename = (
        f"{stem}_GMA_V3_{args.mode}"
        + ("_sterics" if args.sterics else "")
    )

    bundle = export_image_bundle(
        pixels,
        output_dir=output,
        basename=basename,
        dpi=600
    )

    report = {
        "status": "PASS_GMA_V3_ATOMIC_RENDER",
        "complex": stem,
        "mode": args.mode,
        "preview": args.preview,
        "secondary_structure": secondary_report,
        "topology": topology["report"],
        "sidechains": sidechain_report,
        "steric_analysis": steric_report,
        "displayed_steric_warnings": (
            displayed_warnings
        ),
        "surface_faces": (
            int(surface.n_cells)
            if surface is not None
            else 0
        ),
        "ligand_displacement_A": displacement,
        "camera": camera_report,
        "capture": capture_report,
        "export": bundle,
        "png": bundle["png"]["path"],
        "tiff": bundle["tiff"]["path"],
        "chemical_interactions_rendered": False,
        "publication_ready": False
    }

    report_dir = (
        ROOT / "outputs" / "reports"
        / "visualization_v3"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = report_dir / (
        f"{args.only}_GMA_V3_"
        f"{args.mode}_{unique_run_id()}.json"
    )

    write_json_report(
        report_path,
        report
    )

    write_json_report(
        report_dir / (
            f"{args.only}_GMA_V3_latest.json"
        ),
        report
    )

    print(json.dumps({
        "status": report["status"],
        "sidechains": sidechain_report,
        "steric_analysis": steric_report,
        "png": report["png"],
        "tiff": report["tiff"]
    }, indent=2))

    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
