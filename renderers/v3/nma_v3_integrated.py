"""
MolArch NMA V3 integrated renderer.
"""

from pathlib import Path
import argparse
import json
import sys
import time
import traceback

import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from molarch.visualization.structure import (
    resolve_complex,
    load_protein_atoms,
    load_ligand,
)

from molarch.visualization.network_rendering import (
    build_nma_scene,
)

from molarch.visualization.export import (
    capture_plotter,
    export_image_bundle,
    write_json_report,
    unique_run_id,
    sha256_file,
)


FIGURE_DIR = ROOT / "outputs" / "figures" / "v3"

REPORT_DIR = ROOT / "outputs" / "reports" / "network_v3"

GEOMETRY_DIR = (
    ROOT / "outputs" / "intermediate" / "network_v3"
)


def load_validated_graph(
    identifier,
    resolution,
    mode,
):

    report_path = REPORT_DIR / (
        f"{identifier}_NMA_V3_network_"
        f"{mode}_latest.json"
    )

    with report_path.open(
        encoding="utf-8"
    ) as handle:

        source_report = json.load(handle)

    if source_report["status"] != (
        "PASS_NMA_V3_SPATIAL_NETWORK"
    ):

        raise RuntimeError(
            "Network validation has not passed"
        )

    graph_path = Path(
        source_report["networks"][
            resolution
        ]["graph_file"]
    )

    with graph_path.open(
        encoding="utf-8"
    ) as handle:

        payload = json.load(handle)

    graph = nx.MultiGraph()

    graph.graph.update(
        payload["metadata"]
    )

    for node in payload["nodes"]:

        attrs = dict(node)

        identifier = attrs.pop("id")

        graph.add_node(
            identifier,
            **attrs,
        )

    for edge in payload["edges"]:

        attrs = dict(edge)

        source = attrs.pop("source")
        target = attrs.pop("target")
        key = attrs.pop("key")

        if source not in graph or target not in graph:

            raise ValueError(
                "Unknown graph edge endpoint"
            )

        if graph.has_edge(source, target, key):

            raise ValueError(
                "Duplicate graph edge"
            )

        graph.add_edge(
            source,
            target,
            key=key,
            **attrs,
        )

    summary = source_report["networks"][
        resolution
    ]["summary"]

    if graph.number_of_nodes() != summary["nodes"]:
        raise ValueError("Graph node count mismatch")

    if graph.number_of_edges() != summary["edges"]:
        raise ValueError("Graph edge count mismatch")

    if graph.graph["resolution"] != resolution:
        raise ValueError("Graph resolution mismatch")

    if graph.graph["interaction_mode"] != mode:
        raise ValueError("Graph mode mismatch")

    return graph, graph_path


def verify_coordinates(
    graph,
    ligand_xyz,
    protein_atoms,
):

    errors = []

    for _, data in graph.nodes(data=True):

        if data["node_type"] == "ligand_atom":

            expected = ligand_xyz[
                data["atom_index"]
            ]

        elif data["node_type"] == "protein_atom":

            atom = protein_atoms[
                data["protein_index"]
            ]

            if atom.serial != data["serial"]:

                raise ValueError(
                    "Protein serial mismatch"
                )

            expected = atom.xyz

        else:

            key = tuple(data["residue_key"])

            atoms = [
                atom for atom in protein_atoms
                if tuple(atom.residue_key) == key
            ]

            if not atoms:
                raise ValueError("Unknown residue")

            ca = [
                atom for atom in atoms
                if atom.name.strip() == "CA"
            ]

            method = data["representative_method"]

            if method == "CA_coordinate":

                if len(ca) != 1:
                    raise ValueError("Invalid CA mapping")

                expected = ca[0].xyz

            elif method == "heavy_atom_centroid":

                expected = np.mean(
                    [atom.xyz for atom in atoms],
                    axis=0,
                )

            else:

                raise ValueError(
                    "Unknown residue representative"
                )

        error = float(
            np.linalg.norm(
                np.asarray(data["xyz"])
                - np.asarray(expected)
            )
        )

        errors.append(error)

    for _, _, _, edge in graph.edges(
        keys=True,
        data=True,
    ):

        if edge["edge_type"] == "covalent":
            continue

        expected_ligand = ligand_xyz[
            edge["ligand_index"]
        ]

        expected_protein = np.asarray(
            protein_atoms[
                edge["protein_index"]
            ].xyz
        )

        errors.append(
            float(
                np.linalg.norm(
                    np.asarray(
                        edge["ligand_anchor_xyz"]
                    ) - expected_ligand
                )
            )
        )

        errors.append(
            float(
                np.linalg.norm(
                    np.asarray(
                        edge["protein_anchor_xyz"]
                    ) - expected_protein
                )
            )
        )

        distance = float(
            np.linalg.norm(
                expected_ligand
                - expected_protein
            )
        )

        errors.append(
            abs(distance - edge["distance_A"])
        )

    maximum = max(errors, default=0.0)

    if not np.isfinite(errors).all():
        raise ValueError("Non-finite coordinate error")

    if maximum > 1e-6:
        raise ValueError(
            f"Coordinate verification failed: {maximum}"
        )

    return maximum


def render_nma(args, report):

    stem, protein_path, ligand_path = (
        resolve_complex(ROOT, args.only)
    )

    protein_atoms = load_protein_atoms(
        protein_path
    )

    ligand, ligand_xyz = load_ligand(
        ligand_path
    )

    ligand_xyz = np.asarray(
        ligand_xyz,
        dtype=float,
    )

    graph, graph_path = load_validated_graph(
        args.only,
        args.resolution,
        args.interaction_mode,
    )

    if graph.graph["complex"] != stem:

        raise ValueError(
            "Graph and structure complex mismatch"
        )

    coordinate_error = verify_coordinates(
        graph,
        ligand_xyz,
        protein_atoms,
    )

    report.update(
        complex=stem,
        graph_file=str(graph_path),
        graph_sha256=sha256_file(graph_path),
        protein_sha256=sha256_file(protein_path),
        ligand_sha256=sha256_file(ligand_path),
        maximum_coordinate_error_A=coordinate_error,
    )

    size = (
        (1600, 1200)
        if args.preview
        else (4800, 3600)
    )

    if args.interactive:
        size = (1200, 700)

    print("[RUNNING] Building NMA molecular scene")

    plotter, surface, layers, scene_report = (
        build_nma_scene(
            graph,
            protein_atoms,
            ligand_xyz,
            window_size=size,
            interactive=args.interactive,
        )
    )

    report["scene"] = scene_report

    basename = (
        f"{stem}_NMA_V3_"
        f"{args.resolution}_"
        f"{args.interaction_mode}"
    )

    try:

        if args.interactive:

            print(
                "[RUNNING] Native interactive viewer"
            )

            plotter.show()

            report["status"] = (
                "PASS_NMA_V3_INTERACTIVE_SESSION"
            )

            return

        pixels, capture_report = capture_plotter(
            plotter,
            expected_size=size,
        )

        report["capture"] = capture_report

    finally:

        plotter.close()

    export = export_image_bundle(
        pixels,
        FIGURE_DIR,
        basename,
        dpi=600,
    )

    if export["status"] != "PASS_IMAGE_EXPORT":

        raise RuntimeError(
            "NMA image export failed"
        )

    report["image_export"] = export

    report["png"] = export["png"]["path"]

    report["tiff"] = export["tiff"]["path"]

    surface_path = GEOMETRY_DIR / (
        f"{basename}_surface_"
        f"{report['run_id']}.vtp"
    )

    surface.save(str(surface_path))

    report["surface_file"] = str(surface_path)

    report["status"] = (
        "PASS_NMA_V3_PREVIEW"
        if args.preview
        else "PASS_NMA_V3_RENDER"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default="1AAP",
    )

    parser.add_argument(
        "--resolution",
        choices=["atomic", "residue"],
        default="atomic",
    )

    parser.add_argument(
        "--interaction-mode",
        choices=["primary", "heavy", "combined"],
        default="combined",
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--preview",
        action="store_true",
    )

    modes.add_argument(
        "--interactive",
        action="store_true",
    )

    args = parser.parse_args()

    for directory in (
        FIGURE_DIR,
        REPORT_DIR,
        GEOMETRY_DIR,
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    report = {
        "target": args.only,
        "resolution": args.resolution,
        "interaction_mode": args.interaction_mode,
        "run_id": unique_run_id(),
        "status": "RUNNING",
        "preview": args.preview,
        "interactive": args.interactive,
        "publication_ready": False,
        "chemical_validation": False,
    }

    started = time.perf_counter()

    exit_code = 0

    try:

        render_nma(args, report)

    except Exception as exc:

        report["status"] = "FAIL_NMA_V3_RENDER"

        report["error"] = str(exc)

        report["traceback"] = traceback.format_exc()

        print(report["traceback"])

        exit_code = 1

    report["runtime_seconds"] = round(
        time.perf_counter() - started,
        4,
    )

    run_type = (
        "interactive"
        if args.interactive
        else "preview"
        if args.preview
        else "full"
    )

    prefix = (
        f"{args.only}_NMA_V3_"
        f"{args.resolution}_"
        f"{args.interaction_mode}_"
        f"{run_type}"
    )

    unique_path = REPORT_DIR / (
        f"{prefix}_{report['run_id']}.json"
    )

    latest_path = REPORT_DIR / (
        f"{prefix}_latest.json"
    )

    write_json_report(unique_path, report)

    write_json_report(latest_path, report)

    print("=" * 65)

    print("Status:", report["status"])

    print("Runtime:", report["runtime_seconds"])

    print("PNG:", report.get("png"))

    print("TIFF:", report.get("tiff"))

    print("Report:", latest_path)

    print("=" * 65)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
