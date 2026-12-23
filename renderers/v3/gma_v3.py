"""
MolArch GMA V3 integrated molecular renderer.

Structural context, chemical candidates and
geometric warnings in one coordinate system.
"""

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
    group_residues,
)

from molarch.visualization.surfaces import (
    molecular_surface,
)

from molarch.visualization.secondary import (
    assign_secondary_structure,
)

from molarch.visualization.ribbons import (
    build_secondary_ribbons,
    add_secondary_ribbons,
)

from molarch.visualization.composition import (
    configure_molecular_camera,
    simplify_display_surface,
)

from molarch.visualization.primitives import (
    add_ligand,
)

from molarch.visualization.sidechains import (
    build_residue_topology,
    add_residue_sidechains,
)

from molarch.visualization.integration import (
    require,
    load_unified_dataset,
    validate_scene_anchors,
    add_integrated_interactions,
    add_integrated_legend,
)

from molarch.visualization.annotations import (
    add_gma_header,
    add_scientific_footer,
)

from molarch.visualization.export import (
    capture_plotter,
    export_image_bundle,
    write_json_report,
    unique_run_id,
)


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default="1AAP"
    )

    parser.add_argument(
        "--mode",
        choices=["surface", "mesh", "atomic"],
        default="surface"
    )

    parser.add_argument(
        "--interaction-mode",
        choices=["primary", "heavy", "combined"],
        default="combined"
    )

    parser.add_argument(
        "--preview",
        action="store_true"
    )

    parser.add_argument(
        "--interaction-labels",
        action="store_true"
    )

    parser.add_argument(
        "--no-residue-labels",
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
        "--padding",
        type=float,
        default=1.30
    )

    parser.add_argument(
        "--surface-opacity",
        type=float,
        default=0.12
    )

    parser.add_argument(
        "--ribbon-opacity",
        type=float,
        default=0.32
    )

    parser.add_argument(
        "--focus",
        choices=["pocket", "full"],
        default="pocket"
    )

    args = parser.parse_args()

    if not 0 <= args.surface_opacity <= 1:

        parser.error(
            "Surface opacity must be between 0 and 1"
        )

    if not 0 <= args.ribbon_opacity <= 1:

        parser.error(
            "Ribbon opacity must be between 0 and 1"
        )

    if args.padding < 1:

        parser.error(
            "Padding must be at least 1.0"
        )

    return args


def main():

    args = parse_arguments()

    print("=" * 72)
    print("MOLARCH GMA V3 INTEGRATED RENDERER")
    print("=" * 72)

    stem, protein_path, ligand_path = (
        resolve_complex(ROOT, args.only)
    )

    print("[INFO] Complex:", stem)

    atoms = load_protein_atoms(
        protein_path
    )

    ligand, ligand_xyz = load_ligand(
        ligand_path
    )

    original_xyz = ligand_xyz.copy()

    print(
        "[INFO] Protein heavy atoms:",
        len(atoms)
    )

    print(
        "[INFO] Ligand atoms:",
        ligand.GetNumAtoms()
    )

    print("[RUNNING] Unified interaction loading")

    dataset, source_report = (
        load_unified_dataset(ROOT, stem)
    )

    print("[RUNNING] Molecular anchor mapping")

    records, mappings, mapping_report = (
        validate_scene_anchors(
            dataset,
            ligand,
            atoms,
            mode=args.interaction_mode
        )
    )

    print(
        "[PASS] Mapped interaction records:",
        len(records)
    )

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

    require(
        len(ribbons) > 0,
        "No secondary structure geometry"
    )

    print("[RUNNING] Pocket selection")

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

    nearby_residues = group_residues(
        nearby
    )

    all_residues = group_residues(
        atoms
    )

    # Include every residue supporting a displayed
    # interaction, even when outside the 4 A cutoff.

    selected_keys = set(
        nearby_residues.keys()
    )

    selected_keys.update(
        tuple(row["residue_key"])
        for row in mappings
    )

    residues = {
        key: all_residues[key]
        for key in selected_keys
    }

    print(
        "[INFO] Selected residues:",
        len(residues)
    )

    print("[RUNNING] Residue topology")

    topology = build_residue_topology(
        protein_path,
        atoms,
        residues.keys()
    )

    require(
        not topology["report"]["rejected_bonds"],
        "Residue topology requires review"
    )

    topology_indices = set(
        topology["indices"]
    )

    for mapping in mappings:

        require(
            mapping["protein_index"]
            in topology_indices,
            "Interaction endpoint absent "
            "from displayed residue topology"
        )

    print("[PASS] Interaction residue topology")

    surface = None
    display_surface = None

    if args.mode != "atomic":

        print("[RUNNING] Pocket envelope")

        surface = molecular_surface(
            pocket,
            spacing=0.30,
            smoothing_A=0.35
        )

        require(
            surface.n_cells > 0,
            "Empty pocket surface"
        )

        if args.mode == "mesh":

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

    try:

        plotter.set_background("white")

        plotter.enable_anti_aliasing("fxaa")

        print("[RUNNING] Protein ribbons")

        add_secondary_ribbons(
            plotter,
            ribbons,
            opacity=args.ribbon_opacity
        )

        if args.focus == "full":

            visible.extend([
                np.asarray(
                    ribbon["mesh"].points
                )
                for ribbon in ribbons
            ])

        if args.mode == "surface":

            plotter.add_mesh(
                surface,
                name="pocket_surface",
                color="#A4C6DC",
                opacity=args.surface_opacity,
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
                opacity=0.05,
                smooth_shading=True,
                show_scalar_bar=False
            )

            plotter.add_mesh(
                display_surface,
                name="pocket_wireframe",
                style="wireframe",
                color="#7195B2",
                opacity=0.20,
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

        visible.append(
            np.asarray([
                atoms[i].xyz
                for i in topology["indices"]
            ])
        )

        print("[RUNNING] Ligand architecture")

        add_ligand(
            plotter,
            ligand,
            ligand_xyz,
            atom_radius=0.31,
            bond_radius=0.12
        )

        print("[RUNNING] Chemical interaction layer")

        interaction_report = (
            add_integrated_interactions(
                plotter,
                dataset,
                records,
                mode=args.interaction_mode,
                show_labels=args.interaction_labels
            )
        )

        if records:

            visible.append(
                np.asarray([
                    record["protein"]["xyz"]
                    for record in records
                ])
            )

        print("[RUNNING] Residue annotations")

        label_points = []
        labels = []

        if not args.no_residue_labels:

            ligand_center = ligand_xyz.mean(
                axis=0
            )

            for key in sorted(residues):

                group = residues[key]

                xyz = np.asarray([
                    atom.xyz
                    for atom in group
                ])

                center = xyz.mean(axis=0)

                direction = (
                    center - ligand_center
                )

                norm = np.linalg.norm(
                    direction
                )

                if norm > 1e-8:

                    direction /= norm

                else:

                    direction = np.array([
                        0.0, 1.0, 0.0
                    ])

                anchor = (
                    center + direction * 1.2
                )

                label_points.append(anchor)

                labels.append(group[0].label)

            if label_points:

                label_points = np.asarray(
                    label_points
                )

                plotter.add_point_labels(
                    label_points,
                    labels,
                    font_size=(
                        19 if args.preview
                        else 48
                    ),
                    text_color="#253746",
                    show_points=False,
                    shape="rounded_rect",
                    shape_color="white",
                    shape_opacity=0.85,
                    always_visible=True,
                    name="residue_labels"
                )

                visible.append(label_points)

        print("[RUNNING] Scene composition")

        legend_report = add_integrated_legend(
            plotter,
            records,
            args.mode
        )

        add_gma_header(
            plotter,
            args.only,
            size,
            subtitle=(
                "Integrated molecular architecture"
            )
        )

        add_scientific_footer(
            plotter,
            size
        )

        plotter.hide_axes()

        camera_report = (
            configure_molecular_camera(
                plotter,
                ligand_xyz,
                np.vstack(visible),
                size,
                padding=args.padding,
                azimuth=args.azimuth,
                elevation=args.elevation
            )
        )

        plotter.reset_camera_clipping_range()

        print("[RUNNING] VTK rendering")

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

    require(
        displacement <= 1e-6,
        "Ligand coordinates changed"
    )

    require(
        interaction_report["rendered_records"]
        == len(records),
        "Interaction count mismatch"
    )

    print("[PASS] Original ligand coordinates")

    output = (
        ROOT
        / "outputs"
        / "figures"
        / "gma_v3"
        / "integrated"
    )

    basename = (
        f"{stem}_GMA_V3_integrated_"
        f"{args.mode}_{args.interaction_mode}_"
        f"{args.focus}"
    )

    bundle = export_image_bundle(
        pixels,
        output_dir=output,
        basename=basename,
        dpi=600
    )

    require(
        bundle["status"] == "PASS_IMAGE_EXPORT",
        "Image export validation failed"
    )

    report = {
        "status": (
            "PASS_GMA_V3_INTEGRATED_PREVIEW"
            if args.preview
            else "PASS_GMA_V3_INTEGRATED_RENDER"
        ),
        "complex": stem,
        "mode": args.mode,
        "interaction_mode": (
            args.interaction_mode
        ),
        "focus": args.focus,
        "preview": args.preview,
        "source_validation": source_report,
        "anchor_mapping": mapping_report,
        "secondary_structure": secondary_report,
        "ribbon_count": len(ribbons),
        "topology": topology["report"],
        "sidechains": sidechain_report,
        "selected_residues": [
            residues[key][0].label
            for key in sorted(residues)
        ],
        "surface_faces": (
            int(surface.n_cells)
            if surface is not None
            else 0
        ),
        "surface_type": (
            "Smoothed geometric VDW envelope"
            if surface is not None
            else None
        ),
        "ligand_atoms": ligand.GetNumAtoms(),
        "ligand_bonds": ligand.GetNumBonds(),
        "ligand_displacement_A": displacement,
        "interactions": interaction_report,
        "legend": legend_report,
        "camera": camera_report,
        "capture": capture_report,
        "export": bundle,
        "png": bundle["png"]["path"],
        "tiff": bundle["tiff"]["path"],
        "chemical_interactions_rendered": (
            interaction_report[
                "rendered_records"
            ] > 0
        ),
        "protonation_validated": False,
        "topology_independently_validated": False,
        "visual_acceptance": False,
        "publication_ready": False,
    }

    report_dir = (
        ROOT
        / "outputs"
        / "reports"
        / "visualization_v3"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = report_dir / (
        f"{args.only}_GMA_V3_integrated_"
        f"{unique_run_id()}.json"
    )

    write_json_report(
        report_path,
        report
    )

    write_json_report(
        report_dir / (
            f"{args.only}_GMA_V3_integrated_latest.json"
        ),
        report
    )

    print(json.dumps({
        "status": report["status"],
        "ligand_atoms": report["ligand_atoms"],
        "ligand_bonds": report["ligand_bonds"],
        "ribbons": report["ribbon_count"],
        "surface_faces": report["surface_faces"],
        "selected_residues": report[
            "selected_residues"
        ],
        "interaction_counts": interaction_report[
            "interaction_counts"
        ],
        "rendered_interactions": interaction_report[
            "rendered_records"
        ],
        "maximum_distance_error_A": (
            mapping_report[
                "maximum_distance_error_A"
            ]
        ),
        "ligand_displacement_A": displacement,
        "png": report["png"],
        "tiff": report["tiff"],
    }, indent=2))

    print("Report:", report_path)

    print("=" * 72)
    print(report["status"])
    print("=" * 72)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())