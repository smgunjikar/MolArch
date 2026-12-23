
"""
MolArch MIC V3 PortMap standalone renderer.
"""

import argparse
import io
import sys
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cairosvg
import numpy as np

from PIL import Image

from molarch.visualization.circuit import (
    build_circuit,
)

from molarch.visualization.circuit_portmap import (
    build_portmap,
)

from molarch.visualization.export import (
    export_image_bundle,
    unique_run_id,
    write_json_report,
)


def main():

    parser = argparse.ArgumentParser(
        description="MolArch MIC V3 PortMap"
    )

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
        "--atom-indices",
        action="store_true",
    )

    args = parser.parse_args()

    started = time.perf_counter()

    print("[RUNNING] Validating scientific backend")

    mol, scientific = build_circuit(
        ROOT,
        args.only,
        mode=args.interaction_mode,
    )

    if scientific["status"] != "PASS_MIC_V3_BACKEND":

        raise RuntimeError(
            "Scientific backend validation failed"
        )

    before = (
        mol.GetConformer()
        .GetPositions()
        .copy()
    )

    print("[RUNNING] Building native PortMap")

    svg_bytes, layout = build_portmap(
        mol,
        scientific,
        identifier=args.only,
        atom_indices=args.atom_indices,
    )

    after = (
        mol.GetConformer()
        .GetPositions()
    )

    if not np.array_equal(before, after):

        raise RuntimeError(
            "Molecular depiction coordinates changed"
        )

    output_dir = (
        ROOT / "outputs" / "figures"
        / "mic_v3" / "portmap"
    )

    report_dir = (
        ROOT / "outputs" / "reports"
        / "circuit_v3"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_id = unique_run_id()

    basename = (
        f"{args.only}_MIC_V3_PORTMAP_"
        f"{args.interaction_mode}"
    )

    svg_path = (
        output_dir
        / f"{basename}_{run_id}.svg"
    )

    svg_path.write_bytes(svg_bytes)

    base_width, base_height = layout["canvas"]

    width = 1800 if args.preview else 4800

    height = round(
        base_height * width / base_width
    )

    print(
        f"[RUNNING] Rasterizing {width} x {height}"
    )

    png_bytes = cairosvg.svg2png(
        bytestring=svg_bytes,
        output_width=width,
        output_height=height,
        background_color="white",
    )

    with Image.open(
        io.BytesIO(png_bytes)
    ) as image:

        pixels = np.asarray(
            image.convert("RGB")
        ).copy()

    if pixels.shape != (height, width, 3):

        raise RuntimeError(
            "Unexpected raster dimensions"
        )

    if np.std(pixels) <= 0:

        raise RuntimeError(
            "Blank PortMap rendering"
        )

    export = export_image_bundle(
        pixels,
        output_dir,
        basename,
        dpi=600,
    )

    if export["status"] != "PASS_IMAGE_EXPORT":

        raise RuntimeError(
            "Image export failed"
        )

    stage = (
        "preview"
        if args.preview
        else "full"
    )

    report = dict(scientific)

    report.update({
        "status": (
            "PASS_MIC_V3_PORTMAP_PREVIEW"
            if args.preview
            else "PASS_MIC_V3_PORTMAP_RENDER"
        ),
        "identifier": args.only,
        "preview": args.preview,
        "interaction_mode": args.interaction_mode,
        "layout": layout,
        "export": export,
        "svg": str(svg_path),
        "png": export["png"]["path"],
        "tiff": export["tiff"]["path"],
        "runtime_seconds": round(
            time.perf_counter() - started,
            4,
        ),
        "visual_acceptance": False,
        "publication_ready": False,
    })

    latest = (
        report_dir
        / f"{basename}_{stage}_latest.json"
    )

    archived = (
        report_dir
        / f"{basename}_{stage}_{run_id}.json"
    )

    write_json_report(
        archived,
        report,
    )

    write_json_report(
        latest,
        report,
    )

    print("=" * 65)
    print("Status:", report["status"])
    print("Native vector:", layout["native_vector"])
    print("Ligand atoms:", layout["ligand_atoms"])
    print("Ligand bonds:", layout["ligand_bonds"])
    print("Residue groups:", layout["residue_groups"])
    print("Interaction records:", layout["interaction_records"])
    print("Rendered records:", layout["rendered_records"])
    print("Unique ports:", layout["unique_ports"])
    print("Shared ports:", layout["shared_ports"])
    print("Long routes:", layout["long_interaction_routes"])
    print("Port collision:", layout["port_collision_check"])
    print("Runtime:", report["runtime_seconds"])
    print("PNG:", report["png"])
    print("TIFF:", report["tiff"])
    print("SVG:", report["svg"])
    print("Report:", latest)
    print("=" * 65)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
