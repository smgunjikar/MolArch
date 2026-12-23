"""
MolArch MIC V3 3D Atlas renderer.
"""

import argparse
import sys
import time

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

from molarch.visualization.circuit_atlas import (
    compose_atlas,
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
        "--preview",
        action="store_true",
    )

    parser.add_argument(
        "--context",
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

    print("[RUNNING] Loading spatial backend")

    scene, backend = build_spatial_circuit(
        ROOT,
        args.only,
        mode="combined",
    )

    original_xyz = scene["ligand_xyz"].copy()

    records, geometry = enrich_spatial_geometry(
        scene,
        backend,
    )

    scale = 1 if args.preview else 3

    scene_size = (
        940 * scale,
        670 * scale,
    )

    atlas_size = (
        1600 * scale,
        1200 * scale,
    )

    plotter = pv.Plotter(
        off_screen=True,
        window_size=scene_size,
    )

    try:

        plotter.set_background("white")

        plotter.enable_anti_aliasing("fxaa")

        print("[RUNNING] Constructing molecular scene")

        scene_report = build_mic_scene(
            plotter,
            scene,
            records,
            show_context=args.context,
            show_sterics=True,
            show_labels=False,
            show_angle=True,
        )

        visible = scene_report["visible_xyz"]

        if args.context:

            # Include complete scene bounds when
            # protein context is requested.

            bounds = plotter.bounds

            corners = np.array([
                [x, y, z]
                for x in (bounds[0], bounds[1])
                for y in (bounds[2], bounds[3])
                for z in (bounds[4], bounds[5])
            ])

            visible = np.vstack([
                visible,
                corners,
            ])

        camera = configure_molecular_camera(
            plotter,
            scene["ligand_xyz"],
            visible,
            scene_size,
            padding=1.22,
            azimuth=args.azimuth,
            elevation=args.elevation,
        )

        plotter.hide_axes()
        plotter.reset_camera_clipping_range()

        print("[RUNNING] Capturing molecular viewport")

        pixels, capture = capture_plotter(
            plotter,
            expected_size=scene_size,
        )

        renderer = plotter.renderer
        def project(point):
            renderer.SetWorldPoint(*map(float, point), 1.0)
            renderer.WorldToDisplay()
            x, y, _ = renderer.GetDisplayPoint()
            return [x / scene_size[0], 1.0 - y / scene_size[1]]

        rendered_by_id = {row["interaction_id"]: row for row in scene_report["rendered_interactions"]}
        require(len(rendered_by_id) == len(records), "Interaction IDs mismatch")
        annotations = []
        for i, row in enumerate(records, 1):
            rendered = rendered_by_id[row["interaction_id"]]
            annotations.append({"label": f"{i:02d}", "uv": project(rendered["label_xyz"]), "color": "#253746"})
        residue_anchors = {}
        for row in records:
            residue_anchors.setdefault(row["protein_residue"], row["protein_xyz"])
        for label, point in residue_anchors.items():
            annotations.append({"label": label, "uv": project(point), "color": "#60788E"})
        scene_report["residue_labels_requested"] = len(residue_anchors)
        scene_report["interaction_numbers_requested"] = len(records)

    finally:

        plotter.close()

    require(
        np.array_equal(
            original_xyz,
            scene["ligand_xyz"],
        ),
        "Original ligand coordinates changed",
    )

    require(
        np.array_equal(
            original_xyz,
            scene["mol"].GetConformer().GetPositions(),
        ),
        "Original ligand conformer changed",
    )

    require(
        scene_report["rendered_records"]
        == len(records),
        "Interaction record count mismatch",
    )

    print("[RUNNING] Composing scientific atlas")

    atlas, atlas_report = compose_atlas(
        pixels,
        records,
        args.only,
        size=atlas_size,
        annotations=annotations,
    )

    require(
        atlas_report["register_count"]
        == len(records),
        "Incomplete interaction register",
    )

    require(atlas_report["annotation_count"] == len(annotations), "Incomplete annotations")

    basename = (
        f"{args.only}_MIC_V3_3D_ATLAS_"
        f"{'context' if args.context else 'atomic'}_"
        f"{'preview' if args.preview else 'full'}"
    )

    output_dir = (
        ROOT / "outputs" / "figures"
        / "mic_v3_atlas"
    )

    print("[RUNNING] Exporting atlas")

    export = export_image_bundle(
        atlas,
        output_dir,
        basename,
        dpi=600,
    )

    require(
        export["status"] == "PASS_IMAGE_EXPORT",
        "Atlas export failed",
    )

    scene_report.pop("visible_xyz")

    report = {
        "status": (
            "PASS_MIC_V3_ATLAS_PREVIEW"
            if args.preview
            else "PASS_MIC_V3_ATLAS_RENDER"
        ),
        "identifier": args.only,
        "preview": args.preview,
        "context": args.context,
        "geometry": geometry,
        "scene": scene_report,
        "atlas": atlas_report,
        "camera": camera,
        "capture": capture,
        "export": export,
        "original_ligand_displacement_A": 0.0,
        "ligand_atoms": backend["ligand_atoms"],
        "ligand_bonds": backend["ligand_bonds"],
        "png": export["png"]["path"],
        "tiff": export["tiff"]["path"],
        "protonation_validated": False,
        "topology_independently_validated": False,
        "visual_acceptance": False,
        "publication_ready": False,
        "runtime_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    report_dir = (
        ROOT / "outputs" / "reports"
        / "mic_v3_atlas"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    latest = (
        report_dir / f"{basename}_latest.json"
    )

    archive = (
        report_dir
        / f"{basename}_{unique_run_id()}.json"
    )

    write_json_report(archive, report)
    write_json_report(latest, report)

    print("=" * 70)
    print("Status:", report["status"])
    print("Ligand atoms:", report["ligand_atoms"])
    print("Ligand bonds:", report["ligand_bonds"])
    print("Register records:", atlas_report["register_count"])
    print("Candidates:", atlas_report["candidate_count"])
    print("Warnings:", atlas_report["warning_count"])
    print("Hydrogen geometries:", atlas_report["hydrogen_geometry_count"])
    print("Text bounds checked:", atlas_report["text_bounds_checked"])
    print("Dimensions:", atlas_size)
    print("Original displacement: 0.0 A")
    print("PNG:", report["png"])
    print("TIFF:", report["tiff"])
    print("Report:", latest)
    print("Runtime:", report["runtime_seconds"])
    print("=" * 70)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
