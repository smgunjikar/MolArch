
"""
MolArch MIC V3 3D renderer.

Coordinate-preserving spatial interaction rendering.
"""

import argparse
import sys
import time

from collections import Counter
from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:

    sys.path.insert(0, str(ROOT))

from molarch.visualization.circuit_3d import (
    build_spatial_circuit,
    require,
)

from molarch.visualization.circuit_geometry import (
    enrich_spatial_geometry,
)

from molarch.visualization.circuit_scene import (
    build_mic_scene,
)

from molarch.visualization.composition import (
    configure_molecular_camera,
)

from molarch.visualization.export import (
    capture_plotter,
    export_image_bundle,
    write_json_report,
    unique_run_id,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default="1AAP",
    )

    parser.add_argument(
        "--interaction-mode",
        choices=["primary", "heavy", "combined"],
        default="combined",
    )

    parser.add_argument(
        "--preview",
        action="store_true",
    )

    parser.add_argument(
        "--context",
        action="store_true",
    )

    parser.add_argument(
        "--labels",
        action="store_true",
    )

    parser.add_argument(
        "--hide-sterics",
        action="store_true",
    )

    parser.add_argument(
        "--no-angle",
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

    return parser.parse_args()


def main():

    args = parse_args()

    started = time.perf_counter()

    print("[RUNNING] Building spatial backend")

    scene, backend = build_spatial_circuit(
        ROOT,
        args.only,
        mode=args.interaction_mode,
    )

    original_xyz = scene["ligand_xyz"].copy()

    print("[RUNNING] Verifying explicit geometry")

    records, geometry_report = (
        enrich_spatial_geometry(
            scene,
            backend,
        )
    )

    print(
        "[PASS] Verified hydrogen geometries:",
        geometry_report[
            "verified_hydrogen_geometries"
        ],
    )

    size = (
        (1600, 1200)
        if args.preview
        else (4800, 3600)
    )

    plotter = pv.Plotter(
        off_screen=True,
        window_size=size,
    )

    try:

        plotter.set_background("white")

        plotter.enable_anti_aliasing("fxaa")

        print("[RUNNING] Building MIC 3D scene")

        scene_report = build_mic_scene(
            plotter,
            scene,
            records,
            show_context=args.context,
            show_sterics=not args.hide_sterics,
            show_labels=args.labels,
            show_angle=not args.no_angle,
        )

        camera = configure_molecular_camera(
            plotter,
            scene["ligand_xyz"],
            scene_report["visible_xyz"],
            size,
            padding=1.35,
            azimuth=args.azimuth,
            elevation=args.elevation,
        )

        plotter.hide_axes()

        scale = size[0] / 1600

        plotter.add_text(
            f"MolArch MIC V3 3D | {args.only}",
            position="upper_left",
            font_size=round(16 * scale),
            color="#253746",
            name="mic_title",
        )

        plotter.add_text(
            "Spatial molecular interaction geometry",
            position=(
                int(size[0] * 0.015),
                int(size[1] * 0.91),
            ),
            font_size=round(10 * scale),
            color="#60788E",
            name="mic_subtitle",
        )

        plotter.add_text(
            "Docked pose | Computational candidates\n"
            "Protonation and topology require validation",
            position="lower_left",
            font_size=round(9 * scale),
            color="#60788E",
            name="mic_footer",
        )

        plotter.reset_camera_clipping_range()

        print("[RUNNING] Capturing spatial render")

        pixels, capture_report = capture_plotter(
            plotter,
            expected_size=size,
        )

    finally:

        plotter.close()

    require(
        np.array_equal(
            original_xyz,
            scene["ligand_xyz"],
        ),
        "Ligand coordinates changed",
    )

    require(
        np.array_equal(
            original_xyz,
            scene["mol"].GetConformer().GetPositions(),
        ),
        "Ligand conformer changed",
    )

    output_dir = (
        ROOT / "outputs" / "figures"
        / "mic_v3_3d"
    )

    basename = (
        f"{args.only}_MIC_V3_3D_"
        f"{args.interaction_mode}_"
        f"{'preview' if args.preview else 'full'}"
    )

    export = export_image_bundle(
        pixels,
        output_dir,
        basename,
        dpi=600,
    )

    require(
        export["status"] == "PASS_IMAGE_EXPORT",
        "Image export failed",
    )

    # Remove NumPy arrays from the JSON report.

    scene_report.pop("visible_xyz")

    report = {
        "status": (
            "PASS_MIC_V3_3D_PREVIEW"
            if args.preview
            else "PASS_MIC_V3_3D_RENDER"
        ),
        "identifier": args.only,
        "interaction_mode": args.interaction_mode,
        "preview": args.preview,
        "geometry": geometry_report,
        "scene": scene_report,
        "camera": camera,
        "capture": capture_report,
        "export": export,
        "ligand_atoms": backend["ligand_atoms"],
        "ligand_bonds": backend["ligand_bonds"],
        "original_ligand_displacement_A": 0.0,
        "interaction_counts": dict(Counter(
            row["type"]
            for row in scene_report[
                "rendered_interactions"
            ]
        )),
        "png": export["png"]["path"],
        "tiff": export["tiff"]["path"],
        "visual_acceptance": False,
        "publication_ready": False,
        "protonation_validated": False,
        "topology_independently_validated": False,
        "runtime_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    report_dir = (
        ROOT / "outputs" / "reports"
        / "mic_v3_3d"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    latest = (
        report_dir / f"{basename}_latest.json"
    )

    archived = (
        report_dir
        / f"{basename}_{unique_run_id()}.json"
    )

    write_json_report(archived, report)
    write_json_report(latest, report)

    print("=" * 70)

    print("Status:", report["status"])
    print("Ligand atoms:", report["ligand_atoms"])
    print("Ligand bonds:", report["ligand_bonds"])

    print(
        "Rendered interactions:",
        scene_report["rendered_records"],
    )

    print(
        "Interaction counts:",
        report["interaction_counts"],
    )

    print(
        "Explicit hydrogens:",
        scene_report["explicit_hydrogens"],
    )

    print(
        "Interacting residues:",
        scene_report["residue_count"],
    )

    print(
        "Original displacement:",
        report["original_ligand_displacement_A"],
        "A",
    )

    print("PNG:", report["png"])
    print("TIFF:", report["tiff"])
    print("Runtime:", report["runtime_seconds"])
    print("Report:", latest)

    print("=" * 70)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
