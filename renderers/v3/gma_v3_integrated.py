"""
MOLARCH GMA V3 INTEGRATED RENDERER

Coordinate-preserving molecular visualization.
Chemical interactions remain computational candidates.
"""

from pathlib import Path
import argparse
import sys
import time
import traceback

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


FIGURE_DIR = ROOT / "outputs" / "figures" / "v3"

REPORT_DIR = (
    ROOT
    / "outputs"
    / "reports"
    / "visualization_v3"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check(report, name, condition):
    passed = bool(condition)
    report["checks"][name] = passed

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}",
        flush=True,
    )

    require(passed, name)


def parse_args():
    parser = argparse.ArgumentParser(
        description="MolArch GMA V3 integrated renderer"
    )

    parser.add_argument("--only", default="1AAP")

    parser.add_argument(
        "--mode",
        choices=["surface", "mesh", "atomic"],
        default="surface",
    )

    parser.add_argument(
        "--interaction-mode",
        choices=["primary", "heavy", "combined"],
        default="combined",
    )

    parser.add_argument(
        "--focus",
        choices=["pocket", "full"],
        default="pocket",
    )

    parser.add_argument(
        "--preview",
        action="store_true",
    )

    parser.add_argument(
        "--interaction-labels",
        action="store_true",
    )

    parser.add_argument(
        "--no-residue-labels",
        action="store_true",
    )

    parser.add_argument(
        "--azimuth",
        type=float,
        default=45.0,
    )

    parser.add_argument(
        "--elevation",
        type=float,
        default=25.0,
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=1.30,
    )

    parser.add_argument(
        "--surface-opacity",
        type=float,
        default=0.12,
    )

    parser.add_argument(
        "--ribbon-opacity",
        type=float,
        default=0.32,
    )

    args = parser.parse_args()

    for name in (
        "azimuth",
        "elevation",
        "padding",
        "surface_opacity",
        "ribbon_opacity",
    ):
        if not np.isfinite(getattr(args, name)):
            parser.error(f"{name} must be finite")

    if not 1.0 <= args.padding <= 3.0:
        parser.error("padding must be between 1 and 3")

    for name in ("surface_opacity", "ribbon_opacity"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            parser.error(f"{name} must be between 0 and 1")

    return args


def coordinates(atoms):
    return np.asarray(
        [atom.xyz for atom in atoms],
        dtype=np.float64,
    ).reshape(-1, 3)


def add_residue_labels(plotter, residue_groups):
    points = []
    labels = []

    for key, atoms in residue_groups.items():

        ca = next(
            (atom for atom in atoms if atom.name == "CA"),
            None,
        )

        point = (
            np.asarray(ca.xyz)
            if ca is not None
            else coordinates(atoms).mean(axis=0)
        )

        chain, resid, icode, residue = key

        points.append(point)

        labels.append(
            f"{residue}{resid}{icode}.{chain or '_'}"
        )

    if not points:
        return 0

    plotter.add_point_labels(
        np.asarray(points),
        labels,
        font_size=14,
        text_color="#263746",
        show_points=False,
        shape=None,
        always_visible=False,
    )

    return len(labels)


def render(args, report):

    print("[RUNNING] Resolving molecular inputs")

    stem, protein_path, ligand_path = resolve_complex(
        ROOT,
        args.only,
    )

    protein_atoms = load_protein_atoms(protein_path)

    ligand, ligand_xyz = load_ligand(ligand_path)

    ligand_xyz = np.asarray(
        ligand_xyz,
        dtype=np.float64,
    )

    original_xyz = ligand.GetConformer().GetPositions().copy()

    report["complex"] = stem
    report["protein_file"] = str(protein_path)
    report["ligand_file"] = str(ligand_path)

    check(
        report,
        "protein_loaded",
        len(protein_atoms) > 0,
    )

    check(
        report,
        "ligand_loaded",
        ligand.GetNumAtoms() > 0,
    )

    check(
        report,
        "finite_ligand_coordinates",
        np.isfinite(ligand_xyz).all(),
    )

    if args.only.upper() == "1AAP":
        check(
            report,
            "pilot_ligand_atom_count",
            ligand.GetNumAtoms() == 33,
        )

        check(
            report,
            "pilot_ligand_bond_count",
            ligand.GetNumBonds() == 36,
        )

    report["protein_heavy_atoms"] = len(protein_atoms)
    report["ligand_atoms"] = ligand.GetNumAtoms()
    report["ligand_bonds"] = ligand.GetNumBonds()

    print("[RUNNING] Loading unified interactions")

    dataset, source_report = load_unified_dataset(
        ROOT,
        stem,
    )

    report["source_validation"] = source_report

    check(
        report,
        "unified_dataset_valid",
        dataset["status"] == "PASS_UNIFIED_ANCHOR_MAPPING",
    )

    records, mappings, mapping_report = (
        validate_scene_anchors(
            dataset,
            ligand,
            protein_atoms,
            mode=args.interaction_mode,
        )
    )

    report["anchor_mapping"] = mapping_report

    check(
        report,
        "anchor_mapping_passed",
        mapping_report["status"] == "PASS_SCENE_ANCHOR_MAPPING",
    )

    check(
        report,
        "interaction_records_present",
        len(records) > 0,
    )

    check(
        report,
        "all_anchors_mapped",
        len(records) == len(mappings),
    )

    report["selected_interaction_records"] = len(records)

    print("[RUNNING] Selecting binding pocket")

    pocket_atoms = select_pocket(
        protein_atoms,
        ligand_xyz,
        cutoff=6.0,
        whole_residues=False,
    )

    nearby_atoms = select_pocket(
        protein_atoms,
        ligand_xyz,
        cutoff=4.5,
        whole_residues=True,
    )

    nearby_groups = group_residues(nearby_atoms)

    check(
        report,
        "pocket_atoms_present",
        len(pocket_atoms) > 0,
    )

    check(
        report,
        "nearby_residues_present",
        len(nearby_groups) > 0,
    )

    report["pocket_heavy_atoms"] = len(pocket_atoms)
    report["nearby_residues"] = len(nearby_groups)
    report["pocket_cutoff_A"] = 6.0
    report["sidechain_selection_cutoff_A"] = 4.5

    window_size = (
        (1600, 1200)
        if args.preview
        else (4800, 3600)
    )

    plotter = pv.Plotter(
        off_screen=True,
        window_size=window_size,
    )

    try:

        plotter.set_background("white")
        plotter.enable_anti_aliasing("fxaa")

        plotter.hide_axes()

        print("[RUNNING] Assigning secondary structure")

        secondary_result = assign_secondary_structure(
            protein_path
        )

        # Support direct assignments or assignments
        # returned with an accompanying audit report.
        if isinstance(secondary_result, tuple):
            assignments = secondary_result[0]
        else:
            assignments = secondary_result

        ribbon_result = build_secondary_ribbons(
            protein_atoms,
            assignments,
        )

        if isinstance(ribbon_result, tuple):
            ribbons = ribbon_result[0]
        else:
            ribbons = ribbon_result

        check(
            report,
            "secondary_ribbons_present",
            len(ribbons) > 0,
        )

        add_secondary_ribbons(
            plotter,
            ribbons,
            opacity=args.ribbon_opacity,
        )

        report["secondary_structure_rendered"] = True

        visible_points = [
            ligand_xyz,
            coordinates(pocket_atoms),
            coordinates(nearby_atoms),
        ]

        if args.mode in ("surface", "mesh"):

            print("[RUNNING] Generating protein pocket surface")

            surface = molecular_surface(
                pocket_atoms,
                spacing=0.30,
                padding=3.0,
                smoothing_A=0.35,
            )

            check(
                report,
                "surface_geometry_present",
                surface.n_points > 0 and surface.n_cells > 0,
            )

            report["surface_vertices"] = int(surface.n_points)
            report["surface_cells"] = int(surface.n_cells)

            report["surface_type"] = (
                "Smoothed geometric van der Waals occupancy envelope"
            )

            display_surface = simplify_display_surface(
                surface,
                reduction=0.50,
            )

            if args.mode == "surface":

                plotter.add_mesh(
                    display_surface,
                    color="#8CB7D9",
                    opacity=args.surface_opacity,
                    smooth_shading=True,
                    specular=0.15,
                )

            else:

                plotter.add_mesh(
                    display_surface,
                    color="#527C9F",
                    style="wireframe",
                    opacity=0.32,
                    line_width=0.8,
                )

            visible_points.append(
                np.asarray(surface.points)
            )

        report["protein_pocket_surface_rendered"] = (
            args.mode in ("surface", "mesh")
        )

        print("[RUNNING] Building residue side chains")

        topology_result = build_residue_topology(
            protein_path,
            protein_atoms,
            set(nearby_groups.keys()),
        )

        if isinstance(topology_result, tuple):
            topology = topology_result[0]
        else:
            topology = topology_result

        add_residue_sidechains(
            plotter,
            protein_atoms,
            topology,
            include_backbone=True,
        )

        report["sidechains_rendered"] = True

        print("[RUNNING] Rendering ligand")

        add_ligand(
            plotter,
            ligand,
            ligand_xyz,
            atom_radius=0.27,
            bond_radius=0.10,
        )

        print("[RUNNING] Rendering interaction anchors")

        add_integrated_interactions(
            plotter,
            dataset,
            records,
            mode=args.interaction_mode,
            show_labels=args.interaction_labels,
        )

        report["interactions_rendered"] = True

        if not args.no_residue_labels:

            report["residue_labels"] = add_residue_labels(
                plotter,
                nearby_groups,
            )

        else:

            report["residue_labels"] = 0

        if args.focus == "full":

            visible_points.append(
                coordinates(protein_atoms)
            )

        visible_xyz = np.vstack(visible_points)

        print("[RUNNING] Configuring camera")

        configure_molecular_camera(
            plotter,
            ligand_xyz,
            visible_xyz,
            window_size,
            padding=args.padding,
            azimuth=args.azimuth,
            elevation=args.elevation,
        )

        add_gma_header(
            plotter,
            args.only,
            window_size,
            subtitle="Geometric Molecular Architecture",
        )

        add_integrated_legend(
            plotter,
            records,
            surface_mode=args.mode,
        )

        add_scientific_footer(
            plotter,
            window_size,
        )

        check(
            report,
            "ligand_coordinates_preserved",
            np.allclose(
                original_xyz,
                ligand.GetConformer().GetPositions(),
                atol=1e-6,
                rtol=0,
            ),
        )

        print("[RUNNING] Capturing molecular scene")

        pixels, capture_report = capture_plotter(
            plotter,
            expected_size=window_size,
        )

        report["capture"] = capture_report

    finally:

        plotter.close()

    print("[RUNNING] Exporting PNG and TIFF")

    basename = (
        f"{stem}_GMA_V3_integrated_"
        f"{args.mode}_{args.interaction_mode}_"
        f"{args.focus}"
    )

    bundle = export_image_bundle(
        pixels,
        FIGURE_DIR,
        basename,
        dpi=600,
    )

    report["export"] = bundle

    check(
        report,
        "image_export_passed",
        bundle["status"] == "PASS_IMAGE_EXPORT",
    )

    check(
        report,
        "png_tiff_pixel_equivalence",
        bundle["pixel_equivalence"],
    )

    report["png"] = str(bundle["png"]["path"])
    report["tiff"] = str(bundle["tiff"]["path"])

    check(
        report,
        "png_exists",
        Path(report["png"]).is_file(),
    )

    check(
        report,
        "tiff_exists",
        Path(report["tiff"]).is_file(),
    )

    report["status"] = (
        "PASS_GMA_V3_INTEGRATED_PREVIEW"
        if args.preview
        else "PASS_GMA_V3_INTEGRATED_RENDER"
    )


def main():

    args = parse_args()

    started = time.perf_counter()

    run_id = unique_run_id()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "renderer": "MolArch GMA V3 integrated",
        "renderer_file": str(Path(__file__).resolve()),
        "run_id": run_id,
        "target": args.only,
        "configuration": vars(args),
        "checks": {},
        "status": "RUNNING",
        "publication_ready": False,
        "chemical_validation": False,
        "scientific_limitations": [
            "Computational docking pose",
            "Candidate chemical interactions",
            "Protonation not independently validated",
            "Protein topology not independently validated",
            "Geometric overlap is not an energetic measurement",
            "Pocket envelope is not a solvent-excluded surface",
        ],
    }

    print("=" * 72)
    print("MOLARCH GMA V3 INTEGRATED RENDERER")
    print("=" * 72)
    print("Renderer:", report["renderer_file"])
    print("Target:", args.only)
    print("Mode:", args.mode)
    print("Interactions:", args.interaction_mode)
    print("Focus:", args.focus)

    exit_code = 0

    try:

        render(args, report)

    except Exception as exc:

        report["status"] = "FAIL_GMA_V3_INTEGRATED"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()

        print(report["traceback"])

        exit_code = 1

    report["runtime_seconds"] = round(
        time.perf_counter() - started,
        4,
    )

    report["passed_checks"] = sum(
        report["checks"].values()
    )

    report["total_checks"] = len(
        report["checks"]
    )

    latest = REPORT_DIR / (
        f"{args.only}_GMA_V3_integrated_latest.json"
    )

    unique = REPORT_DIR / (
        f"{args.only}_GMA_V3_integrated_{run_id}.json"
    )

    write_json_report(unique, report)
    write_json_report(latest, report)

    print("=" * 72)
    print("Status:", report["status"])
    print("Runtime:", report["runtime_seconds"], "seconds")
    print("Report:", latest)

    if "png" in report:
        print("PNG:", report["png"])
        print("TIFF:", report["tiff"])

    print("=" * 72)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
