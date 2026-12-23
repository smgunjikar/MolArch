
"""
MolArch MIC V3
2D molecular interaction circuit renderer.

Outputs:
    SVG
    PNG
    600-DPI LZW TIFF
    JSON scientific report
"""

import argparse
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import (
    FancyBboxPatch,
    ConnectionPatch,
)

from matplotlib.lines import Line2D

from PIL import Image

from rdkit.Chem.Draw import rdMolDraw2D

from molarch.visualization.circuit import (
    build_circuit,
    require,
)

from molarch.visualization.export import (
    export_image_bundle,
    write_json_report,
    publish_file,
    unique_run_id,
    sha256_file,
)


DARK = "#253746"
MUTED = "#60758A"
BORDER = "#DCE3E9"


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="MolArch MIC V3 2D"
    )

    parser.add_argument(
        "--only",
        default="1AAP",
    )

    parser.add_argument(
        "--interaction-mode",
        choices=[
            "primary",
            "combined",
            "heavy",
            "steric",
        ],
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

    return parser.parse_args()


def draw_ligand(
    mol,
    width=1800,
    height=1200,
    atom_indices=False,
):

    drawer = rdMolDraw2D.MolDraw2DCairo(
        width,
        height,
    )

    options = drawer.drawOptions()

    options.clearBackground = True
    options.padding = 0.12
    options.bondLineWidth = 2.5
    options.addStereoAnnotation = True
    options.addAtomIndices = atom_indices

    drawer.DrawMolecule(mol)

    anchors = {}

    for index in range(mol.GetNumAtoms()):

        point = drawer.GetDrawCoords(index)

        anchors[index] = (
            float(point.x),
            float(point.y),
        )

    drawer.FinishDrawing()

    pixels = np.asarray(
        Image.open(
            io.BytesIO(
                drawer.GetDrawingText()
            )
        ).convert("RGB")
    )

    require(
        pixels.shape == (height, width, 3),
        "Unexpected RDKit image dimensions",
    )

    for index, point in anchors.items():

        x, y = point

        require(
            np.isfinite([x, y]).all()
            and 0 <= x <= width
            and 0 <= y <= height,
            f"Invalid drawing anchor: {index}",
        )

    return pixels, anchors


def assign_card_positions(
    interactions,
    anchors,
    image_width,
):

    left = []
    right = []

    ordered = sorted(
        interactions,
        key=lambda row: (
            anchors[row["ligand_index"]][0],
            anchors[row["ligand_index"]][1],
            row["number"],
        ),
    )

    split = (len(ordered) + 1) // 2

    left.extend(ordered[:split])
    right.extend(ordered[split:])

    result = []

    for side, rows in (
        ("left", left),
        ("right", right),
    ):

        rows = sorted(
            rows,
            key=lambda row: (
                anchors[row["ligand_index"]][1],
                row["number"],
            ),
        )

        count = len(rows)

        if count == 0:
            continue

        require(
            count <= 8,
            "Too many interaction cards for this layout. "
            "Use primary mode or implement pagination.",
        )

        card_height = min(
            0.125,
            0.62 / count,
        )

        centers = np.linspace(
            0.78,
            0.22,
            count,
        )

        if count == 1:
            centers = [0.50]

        for row, center in zip(
            rows,
            centers,
        ):

            result.append({
                "interaction": row,
                "side": side,
                "x": (
                    0.025
                    if side == "left"
                    else 0.755
                ),
                "y": float(center - card_height / 2),
                "width": 0.22,
                "height": card_height,
                "center_y": float(center),
            })

    return result


def draw_interaction_card(
    canvas,
    card,
):

    row = card["interaction"]

    x = card["x"]
    y = card["y"]
    w = card["width"]
    h = card["height"]

    color = row["color"]

    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        transform=canvas.transAxes,
        facecolor="white",
        edgecolor=color,
        linewidth=1.25,
        zorder=6,
    )

    canvas.add_patch(patch)

    canvas.plot(
        [x + 0.009, x + 0.009],
        [y + h * 0.15, y + h * 0.85],
        color=color,
        linewidth=3,
        transform=canvas.transAxes,
        zorder=7,
    )

    title = (
        f"I{row['number']:02d}  "
        f"{row['protein_residue']} "
        f"{row['protein_atom']}"
    )

    canvas.text(
        x + 0.019,
        y + h * 0.76,
        title,
        transform=canvas.transAxes,
        fontsize=10,
        fontweight="bold",
        color=DARK,
        va="center",
        zorder=8,
    )

    canvas.text(
        x + 0.019,
        y + h * 0.53,
        row["label"],
        transform=canvas.transAxes,
        fontsize=8,
        color=color,
        va="center",
        zorder=8,
    )

    details = (
        f"{row['distance_A']:.2f} Å"
        f" | Ligand {row['ligand_element']}"
        f"[{row['ligand_index']}]"
    )

    canvas.text(
        x + 0.019,
        y + h * 0.30,
        details,
        transform=canvas.transAxes,
        fontsize=8,
        color=DARK,
        va="center",
        zorder=8,
    )

    extra = ""

    if row["overlap_A"] is not None:

        extra = (
            f"Overlap: {row['overlap_A']:.2f} Å"
        )

    elif row["DHA_angle_deg"] is not None:

        extra = (
            f"D–H···A: "
            f"{row['DHA_angle_deg']:.1f}°"
        )

    if extra:

        canvas.text(
            x + 0.019,
            y + h * 0.10,
            extra,
            transform=canvas.transAxes,
            fontsize=7,
            color=MUTED,
            va="center",
            zorder=8,
        )


def validate_card_layout(cards):

    for card in cards:

        require(
            card["x"] >= 0
            and card["y"] >= 0
            and card["x"] + card["width"] <= 1
            and card["y"] + card["height"] <= 1,
            "Interaction card outside canvas",
        )

    for i, first in enumerate(cards):

        for second in cards[i + 1:]:

            horizontal_overlap = (
                first["x"]
                < second["x"] + second["width"]
                and second["x"]
                < first["x"] + first["width"]
            )

            vertical_overlap = (
                first["y"]
                < second["y"] + second["height"]
                and second["y"]
                < first["y"] + first["height"]
            )

            require(
                not (
                    horizontal_overlap
                    and vertical_overlap
                ),
                "Interaction card collision",
            )

    return True


def build_figure(
    mol,
    report,
    atom_indices=False,
):

    ligand_pixels, anchors = draw_ligand(
        mol,
        atom_indices=atom_indices,
    )

    height, width = ligand_pixels.shape[:2]

    fig = plt.figure(
        figsize=(12, 9),
        facecolor="white",
    )

    canvas = fig.add_axes(
        [0, 0, 1, 1],
        zorder=2,
    )

    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")
    canvas.patch.set_visible(False)

    molecule_ax = fig.add_axes(
        [0.25, 0.24, 0.50, 0.56],
        zorder=1,
    )

    molecule_ax.imshow(ligand_pixels)
    molecule_ax.axis("off")

    fig.text(
        0.035,
        0.955,
        "MolArch MIC V3",
        fontsize=20,
        fontweight="bold",
        color=DARK,
        va="top",
    )

    fig.text(
        0.035,
        0.912,
        "Molecular Interaction Circuit | "
        + report["identifier"],
        fontsize=11,
        color=MUTED,
    )

    fig.text(
        0.50,
        0.85,
        "Ligand molecular structure",
        fontsize=11,
        fontweight="bold",
        color=DARK,
        ha="center",
    )

    fig.text(
        0.50,
        0.825,
        report["depiction"]["signature"]["formula"],
        fontsize=10,
        color=MUTED,
        ha="center",
    )

    cards = assign_card_positions(
        report["interactions"],
        anchors,
        width,
    )

    validate_card_layout(cards)

    rendered_connections = []

    for card in cards:

        row = card["interaction"]

        index = row["ligand_index"]

        anchor = anchors[index]

        end_x = (
            card["x"] + card["width"]
            if card["side"] == "left"
            else card["x"]
        )

        end_y = card["center_y"]

        connection = ConnectionPatch(
            xyA=anchor,
            coordsA="data",
            axesA=molecule_ax,
            xyB=(end_x, end_y),
            coordsB="axes fraction",
            axesB=canvas,
            arrowstyle="-",
            linestyle=(0, (4, 3)),
            linewidth=1.3,
            color=row["color"],
            alpha=0.90,
            zorder=4,
            clip_on=False,
        )

        canvas.add_artist(connection)

        rendered_connections.append({
            "interaction_id": row["interaction_id"],
            "ligand_index": index,
            "drawing_anchor": list(anchor),
            "card_endpoint": [end_x, end_y],
        })

        draw_interaction_card(
            canvas,
            card,
        )

    legend_entries = {}

    for row in report["interactions"]:

        legend_entries[row["label"]] = (
            row["color"]
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=2,
            linestyle="--",
            label=label,
        )
        for label, color
        in legend_entries.items()
    ]

    if handles:

        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.105),
            ncol=min(2, len(handles)),
            frameon=False,
            fontsize=9,
        )

    counts = report["interaction_counts"]

    chemical_count = sum(
        value
        for kind, value in counts.items()
        if kind != "geometric_overlap"
    )

    warning_count = counts.get(
        "geometric_overlap",
        0,
    )

    summary = (
        f"Ligand atoms: {report['ligand_atoms']}"
        f"   |   Bonds: {report['ligand_bonds']}"
        f"   |   Candidates: {chemical_count}"
        f"   |   Warnings: {warning_count}"
    )

    fig.text(
        0.50,
        0.085,
        summary,
        fontsize=9,
        color=DARK,
        ha="center",
    )

    fig.text(
        0.50,
        0.048,
        "Distances originate from the docked 3D pose. "
        "The 2D layout is schematic.",
        fontsize=8,
        color=MUTED,
        ha="center",
    )

    fig.text(
        0.50,
        0.025,
        "Computational interaction candidates; "
        "protonation and topology require validation.",
        fontsize=8,
        color=MUTED,
        ha="center",
    )

    require(
        len(rendered_connections)
        == report["interaction_count"],
        "Incomplete circuit rendering",
    )

    return fig, {
        "status": "PASS_MIC_V3_LAYOUT",
        "interaction_cards": len(cards),
        "rendered_connections": len(
            rendered_connections
        ),
        "card_collision_check": True,
        "drawing_anchor_count": len(anchors),
        "connections": rendered_connections,
        "legend_entries": list(
            legend_entries.keys()
        ),
        "svg_contains_raster_ligand": True,
        "visual_acceptance": False,
    }


def main():

    args = parse_arguments()

    start = time.perf_counter()

    print("[RUNNING] Building MIC scientific backend")

    mol, report = build_circuit(
        ROOT,
        args.only,
        mode=args.interaction_mode,
    )

    print("[PASS] MIC backend")

    print("[RUNNING] Building molecular circuit")

    fig, layout = build_figure(
        mol,
        report,
        atom_indices=args.atom_indices,
    )

    output_dir = (
        ROOT / "outputs" / "figures" / "mic_v3"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir = (
        ROOT / "outputs" / "reports" / "circuit_v3"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    basename = (
        f"{report['complex']}"
        f"_MIC_V3_2D_{args.interaction_mode}"
    )

    run_id = unique_run_id()

    render_dpi = (
        150 if args.preview else 400
    )

    expected_size = (
        1800, 1350
    ) if args.preview else (
        4800, 3600
    )

    try:

        with tempfile.TemporaryDirectory(
            prefix="molarch_mic_"
        ) as temporary:

            temporary = Path(temporary)

            png_temp = temporary / "render.png"
            svg_temp = temporary / "render.svg"

            fig.savefig(
                png_temp,
                dpi=render_dpi,
                facecolor="white",
            )

            fig.savefig(
                svg_temp,
                format="svg",
                facecolor="white",
            )

            with Image.open(png_temp) as image:

                require(
                    image.size == expected_size,
                    "Unexpected rendered dimensions",
                )

                pixels = np.asarray(
                    image.convert("RGB")
                ).copy()

            export = export_image_bundle(
                pixels,
                output_dir,
                basename,
                dpi=600,
            )

            require(
                export["status"]
                == "PASS_IMAGE_EXPORT",
                "MIC image export failed",
            )

            svg_path = (
                output_dir
                / f"{basename}_{run_id}.svg"
            )

            publish_file(
                svg_temp,
                svg_path,
            )

    finally:

        plt.close(fig)

    require(
        svg_path.is_file()
        and svg_path.stat().st_size > 0,
        "SVG publication failed",
    )

    report.update({
        "status": (
            "PASS_MIC_V3_PREVIEW"
            if args.preview
            else "PASS_MIC_V3_RENDER"
        ),
        "preview": args.preview,
        "layout": layout,
        "export": export,
        "png": export["png"]["path"],
        "tiff": export["tiff"]["path"],
        "svg": str(svg_path),
        "svg_sha256": sha256_file(svg_path),
        "runtime_seconds": round(
            time.perf_counter() - start,
            4,
        ),
        "publication_ready": False,
    })

    stage = (
        "preview" if args.preview else "full"
    )

    latest = (
        report_dir
        / (
            f"{args.only}_MIC_V3_2D_"
            f"{args.interaction_mode}_"
            f"{stage}_latest.json"
        )
    )

    historical = (
        report_dir
        / (
            f"{args.only}_MIC_V3_2D_"
            f"{args.interaction_mode}_"
            f"{run_id}.json"
        )
    )

    write_json_report(historical, report)
    write_json_report(latest, report)

    print("=" * 65)

    print("Status:", report["status"])
    print("Ligand atoms:", report["ligand_atoms"])
    print("Ligand bonds:", report["ligand_bonds"])

    print(
        "Formula:",
        report["depiction"]["signature"]["formula"],
    )

    print(
        "Interactions:",
        report["interaction_count"],
    )

    print(
        "Interaction counts:",
        report["interaction_counts"],
    )

    print(
        "Functional groups:",
        dict(Counter(
            row["name"]
            for row in report["functional_groups"]
        )),
    )

    print(
        "Original displacement:",
        report["depiction"][
            "maximum_original_displacement_A"
        ],
        "A",
    )

    print(
        "Rendered connections:",
        layout["rendered_connections"],
    )

    print(
        "Card collision check:",
        layout["card_collision_check"],
    )

    print("PNG:", report["png"])
    print("TIFF:", report["tiff"])
    print("SVG:", report["svg"])
    print("Report:", latest)

    print("=" * 65)


if __name__ == "__main__":

    main()
