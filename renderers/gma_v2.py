
"""
MolArch GMA V2 - Geometric Molecular Architecture

Outputs:
    Standalone interactive Plotly HTML
    4800 x 3600 TIFF, 600 DPI, LZW
    Renderer QC JSON

Scientific scope:
    Candidate molecular visualization.
    No energy or affinity calculations.
"""

from pathlib import Path
from collections import defaultdict
from time import perf_counter

import argparse
import faulthandler
import hashlib
import json

import numpy as np
import plotly.graph_objects as go
import pyvista as pv

from PIL import Image
from skimage.measure import marching_cubes


ROOT = Path(__file__).resolve().parents[1]

FIGURE_DIR = ROOT / "outputs/figures/gma_v2"

HTML_DIR = ROOT / "outputs/html/gma_v2"

REPORT_DIR = ROOT / "outputs/reports/gma_v2"

GRID_SPACING = 0.35

DENSITY_LEVEL = 0.5

MAX_GRID_POINTS = 8_000_000

IMAGE_SIZE = (4800, 3600)

DPI = 600

COLORS = {
    "C": "#C99A47",
    "N": "#497FC5",
    "O": "#D75B5B",
    "S": "#D6A044",
    "H": "#DCE2E8",
    "P": "#E18B42"
}

INTERACTION_COLORS = {
    "Hydrophobic": "#D6A044",
    "HBAcceptor": "#168C70",
    "VdWContact": "#7896B5",
    "GeometricContact": "#9CA3AF",
    "StericOverlap": "#D1495B"
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def write_json(path, data):

    path = Path(path)

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def xyz(atom):

    return np.asarray(
        atom["coordinates_A"],
        dtype=float
    )


def load_model(prefix):

    report = load_json(
        ROOT
        / "outputs/reports/unified"
        / f"{prefix}_unified_report.json"
    )

    reconciliation = load_json(
        ROOT
        / "outputs/reports/geometry"
        / f"{prefix}_geometry_reconciliation.json"
    )

    require(
        report["renderer_data_ready"],
        "Unified model is not ready"
    )

    require(
        reconciliation["renderer_candidate_ready"],
        "Coordinate reconciliation did not pass"
    )

    path = Path(
        report["outputs"]["unified_json"]
    )

    digest = sha256_file(path)

    require(
        digest == report["unified_sha256"],
        "Unified model integrity failure"
    )

    require(
        digest == reconciliation["unified_sha256"],
        "Geometry report belongs to another model"
    )

    return load_json(path), digest


def create_pocket_surface(atoms):

    require(
        bool(atoms),
        "No pocket atoms"
    )

    positions = np.asarray([
        atom["coordinates_A"]
        for atom in atoms
    ])

    lower = positions.min(axis=0) - 5.0

    upper = positions.max(axis=0) + 5.0

    shape = (
        np.ceil(
            (upper - lower) / GRID_SPACING
        ).astype(int) + 1
    )

    require(
        int(np.prod(shape)) <= MAX_GRID_POINTS,
        "Pocket grid exceeds memory limit"
    )

    density = np.zeros(
        tuple(shape),
        dtype=np.float32
    )

    for atom in atoms:

        center = xyz(atom)

        sigma = (
            atom["vdw_radius_A"]
            / np.sqrt(2.0 * np.log(2.0))
        )

        radius = 4.0 * sigma

        start = np.maximum(
            np.floor(
                (center - radius - lower)
                / GRID_SPACING
            ).astype(int),
            0
        )

        stop = np.minimum(
            np.ceil(
                (center + radius - lower)
                / GRID_SPACING
            ).astype(int) + 1,
            shape
        )

        gx = (
            lower[0]
            + np.arange(start[0], stop[0])
            * GRID_SPACING
        )

        gy = (
            lower[1]
            + np.arange(start[1], stop[1])
            * GRID_SPACING
        )

        gz = (
            lower[2]
            + np.arange(start[2], stop[2])
            * GRID_SPACING
        )

        distance_squared = (
            (gx[:, None, None] - center[0]) ** 2
            +
            (gy[None, :, None] - center[1]) ** 2
            +
            (gz[None, None, :] - center[2]) ** 2
        )

        local_density = np.exp(
            -distance_squared
            / (2.0 * sigma ** 2)
        ).astype(np.float32)

        slices = tuple(
            slice(int(a), int(b))
            for a, b in zip(start, stop)
        )

        density[slices] = np.maximum(
            density[slices],
            local_density
        )

    require(
        density.min() < DENSITY_LEVEL < density.max(),
        "Invalid surface isovalue"
    )

    vertices, faces, _, _ = marching_cubes(
        density,
        level=DENSITY_LEVEL,
        spacing=(
            GRID_SPACING,
            GRID_SPACING,
            GRID_SPACING
        ),
        allow_degenerate=False
    )

    vertices += lower

    require(
        len(vertices) > 0 and len(faces) > 0,
        "Empty pocket surface"
    )

    require(
        np.isfinite(vertices).all(),
        "Non-finite surface coordinates"
    )

    return vertices, faces


def build_scene(model):

    ligand_lookup = {
        atom["atom_id"]: atom
        for atom in model["ligand"]["atoms"]
    }

    protein_lookup = {
        atom["atom_id"]: atom
        for atom in model["protein"]["atoms"]
    }

    ligand_heavy = [
        atom
        for atom in ligand_lookup.values()
        if atom["is_heavy"]
    ]

    ligand_bonds = [
        bond
        for bond in model["ligand"]["bonds"]
        if bond["heavy_atom_bond"]
    ]

    pocket_atoms = [
        protein_lookup[record["atom_id"]]
        for record in model["pocket"]["atoms"]
    ]

    vertices, faces = create_pocket_surface(
        pocket_atoms
    )

    edges = []

    for record in model["chemical_interactions"]:

        ligand = ligand_lookup[
            record["ligand_atom_id"]
        ]

        protein = protein_lookup[
            record["protein_atom_id"]
        ]

        flagged = (
            record["interpretation"]
            == "REVIEW_POTENTIAL_OVERLAP"
        )

        edges.append({
            "id": record["interaction_id"],
            "kind": record["interaction_type"],
            "ligand": ligand,
            "protein": protein,
            "distance_A": record["distance_A"],
            "flagged": flagged,
            "geometry": record["geometry"]
        })

    overlap_edges = []

    for record in model["steric_overlaps"]:

        overlap_edges.append({
            "id": record["overlap_id"],
            "ligand": ligand_lookup[
                record["ligand_atom_id"]
            ],
            "protein": protein_lookup[
                record["protein_atom_id"]
            ],
            "distance_A": record["distance_A"],
            "overlap_A": record["vdw_overlap_A"],
            "heavy_heavy": record["heavy_heavy_pair"]
        })

    residue_lookup = {
        record["residue_id"]: record
        for record in model["protein"]["residues"]
    }

    labels = []

    for record in model["residue_summary"]:

        residue = residue_lookup[
            record["residue_id"]
        ]

        labels.append({
            "label": (
                f"{residue['residue_name']}"
                f"{residue['residue_number']}."
                f"{residue['chain']}"
            ),
            "position": residue["centroid_A"]
        })

    return {
        "ligand_lookup": ligand_lookup,
        "protein_lookup": protein_lookup,
        "ligand_heavy": ligand_heavy,
        "ligand_bonds": ligand_bonds,
        "pocket_atoms": pocket_atoms,
        "vertices": vertices,
        "faces": faces,
        "edges": edges,
        "overlaps": overlap_edges,
        "labels": labels
    }


def add_plotly_line(
    figure,
    a,
    b,
    name,
    color,
    width=3,
    dash="solid",
    visible=True,
    showlegend=False,
    hovertext=None
):

    points = np.vstack([a, b])

    figure.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="lines",
            name=name,
            legendgroup=name,
            showlegend=showlegend,
            visible=visible,
            line={
                "color": color,
                "width": width,
                "dash": dash
            },
            text=[hovertext, hovertext],
            hoverinfo="text"
        )
    )


def render_html(model, scene, path):

    figure = go.Figure()

    vertices = scene["vertices"]

    faces = scene["faces"]

    figure.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color="#7896B5",
            opacity=0.22,
            name="Pocket envelope",
            showlegend=True,
            hoverinfo="skip"
        )
    )

    atoms = scene["ligand_heavy"]

    positions = np.asarray([
        xyz(atom)
        for atom in atoms
    ])

    figure.add_trace(
        go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode="markers",
            name="Ligand heavy atoms",
            marker={
                "size": 7,
                "color": [
                    COLORS.get(
                        atom["element"],
                        "#929292"
                    )
                    for atom in atoms
                ]
            },
            text=[
                f"{atom['atom_id']} | {atom['element']}"
                for atom in atoms
            ],
            hoverinfo="text"
        )
    )

    for index, bond in enumerate(
        scene["ligand_bonds"]
    ):

        a = scene["ligand_lookup"][
            bond["begin_atom_id"]
        ]

        b = scene["ligand_lookup"][
            bond["end_atom_id"]
        ]

        add_plotly_line(
            figure,
            xyz(a),
            xyz(b),
            "Ligand bonds",
            "#A98039",
            width=6,
            showlegend=index == 0,
            hovertext=(
                f"Bond order: {bond['bond_order']}"
            )
        )

    seen = set()

    for edge in scene["edges"]:

        kind = edge["kind"]

        if edge["flagged"]:

            name = f"{kind} - overlap review"

            color = INTERACTION_COLORS[
                "StericOverlap"
            ]

        else:

            name = kind

            color = INTERACTION_COLORS.get(
                kind,
                "#929292"
            )

        visible = (
            True
            if kind in (
                "HBAcceptor",
                "Hydrophobic"
            )
            else "legendonly"
        )

        add_plotly_line(
            figure,
            xyz(edge["ligand"]),
            xyz(edge["protein"]),
            name,
            color,
            width=5 if kind == "HBAcceptor" else 3,
            dash="dash",
            visible=visible,
            showlegend=name not in seen,
            hovertext=(
                f"{edge['id']}<br>"
                f"{name}<br>"
                f"{edge['protein']['residue_id']}<br>"
                f"{edge['distance_A']:.3f} A"
            )
        )

        seen.add(name)

    for index, edge in enumerate(
        scene["overlaps"]
    ):

        name = (
            "Heavy-atom overlap"
            if edge["heavy_heavy"]
            else "Hydrogen-related overlap"
        )

        add_plotly_line(
            figure,
            xyz(edge["ligand"]),
            xyz(edge["protein"]),
            name,
            "#D1495B",
            width=5,
            dash="dot",
            visible=(
                True
                if edge["heavy_heavy"]
                else "legendonly"
            ),
            showlegend=name not in seen,
            hovertext=(
                f"{edge['id']}<br>"
                f"Distance: {edge['distance_A']:.3f} A<br>"
                f"Overlap: {edge['overlap_A']:.3f} A"
            )
        )

        seen.add(name)

    labels = scene["labels"]

    if labels:

        positions = np.asarray([
            record["position"]
            for record in labels
        ])

        figure.add_trace(
            go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode="markers+text",
                name="Residue centroids",
                text=[
                    record["label"]
                    for record in labels
                ],
                textposition="top center",
                marker={
                    "size": 4,
                    "color": "#52697D"
                }
            )
        )

    figure.update_layout(
        title={
            "text": (
                "MolArch GMA V2 - "
                + model["complex"]
                + "<br><sup>Candidate model | "
                "Steric and protonation review pending</sup>"
            )
        },
        template="plotly_white",
        scene={
            "aspectmode": "data",
            "xaxis": {"title": "X (A)"},
            "yaxis": {"title": "Y (A)"},
            "zaxis": {"title": "Z (A)"}
        },
        legend={
            "groupclick": "togglegroup"
        },
        margin={
            "l": 0,
            "r": 0,
            "b": 0,
            "t": 90
        }
    )

    figure.write_html(
        str(path),
        include_plotlyjs=True,
        full_html=True,
        config={
            "displaylogo": False,
            "scrollZoom": True
        }
    )


def add_tube(
    plotter,
    a,
    b,
    color,
    radius
):

    a = np.asarray(a)

    b = np.asarray(b)

    if np.linalg.norm(a - b) <= 1e-8:
        return

    line = pv.Line(a, b)

    plotter.add_mesh(
        line.tube(radius=radius),
        color=color,
        smooth_shading=True
    )


def add_dashed_tube(
    plotter,
    a,
    b,
    color,
    radius=0.045,
    dash_count=7
):

    a = np.asarray(a)

    b = np.asarray(b)

    vector = b - a

    for index in range(dash_count):

        start = index / dash_count

        stop = min(
            start + 0.55 / dash_count,
            1.0
        )

        add_tube(
            plotter,
            a + vector * start,
            a + vector * stop,
            color,
            radius
        )


def render_tiff(model, scene, path):

    plotter = pv.Plotter(
        off_screen=True,
        window_size=IMAGE_SIZE
    )

    try:

        plotter.set_background("white")

        faces = scene["faces"]

        pv_faces = np.column_stack([
            np.full(
                len(faces),
                3,
                dtype=np.int64
            ),
            faces.astype(np.int64)
        ]).ravel()

        surface = pv.PolyData(
            scene["vertices"],
            pv_faces
        )

        plotter.add_mesh(
            surface,
            color="#7896B5",
            opacity=0.20,
            smooth_shading=True
        )

        for atom in scene["ligand_heavy"]:

            sphere = pv.Sphere(
                radius=0.23,
                center=xyz(atom),
                theta_resolution=24,
                phi_resolution=24
            )

            plotter.add_mesh(
                sphere,
                color=COLORS.get(
                    atom["element"],
                    "#929292"
                ),
                smooth_shading=True
            )

        for bond in scene["ligand_bonds"]:

            a = scene["ligand_lookup"][
                bond["begin_atom_id"]
            ]

            b = scene["ligand_lookup"][
                bond["end_atom_id"]
            ]

            add_tube(
                plotter,
                xyz(a),
                xyz(b),
                "#A98039",
                radius=0.10
            )

        displayed_chemical = 0

        for edge in scene["edges"]:

            if edge["kind"] not in (
                "Hydrophobic",
                "HBAcceptor"
            ):
                continue

            color = (
                "#D1495B"
                if edge["flagged"]
                else INTERACTION_COLORS[
                    edge["kind"]
                ]
            )

            add_dashed_tube(
                plotter,
                xyz(edge["ligand"]),
                xyz(edge["protein"]),
                color=color,
                radius=0.055
            )

            displayed_chemical += 1

        displayed_overlaps = 0

        for edge in scene["overlaps"]:

            if not edge["heavy_heavy"]:
                continue

            add_dashed_tube(
                plotter,
                xyz(edge["ligand"]),
                xyz(edge["protein"]),
                color="#D1495B",
                radius=0.065
            )

            displayed_overlaps += 1

        if scene["labels"]:

            plotter.add_point_labels(
                np.asarray([
                    record["position"]
                    for record in scene["labels"]
                ]),
                [
                    record["label"]
                    for record in scene["labels"]
                ],
                font_size=26,
                point_size=12,
                text_color="#253746",
                point_color="#52697D",
                shape_opacity=0.55,
                always_visible=True
            )

        plotter.add_text(
            "MolArch | GMA V2",
            position="upper_left",
            font_size=28,
            color="#253746"
        )

        plotter.add_text(
            "Candidate structure - scientific QC pending",
            position="lower_left",
            font_size=20,
            color="#A33D4B"
        )

        plotter.add_legend(
            [
                ["Pocket envelope", "#7896B5"],
                ["Ligand", "#C99A47"],
                ["Hydrophobic", "#D6A044"],
                ["H-bond candidate", "#168C70"],
                ["Heavy-atom overlap", "#D1495B"]
            ],
            bcolor="white",
            size=(0.23, 0.18),
            loc="upper right"
        )

        plotter.view_isometric()

        plotter.reset_camera()

        plotter.camera.zoom(1.10)

        image = plotter.screenshot(
            return_img=True,
            transparent_background=False
        )

        require(
            image is not None,
            "Screenshot generation failed"
        )

    finally:

        plotter.close()

    image = Image.fromarray(
        np.asarray(image)
    ).convert("RGB")

    require(
        image.size == IMAGE_SIZE,
        f"Unexpected image size: {image.size}"
    )

    temporary = path.with_name(
        path.stem + ".tmp.tiff"
    )

    image.save(
        temporary,
        format="TIFF",
        dpi=(DPI, DPI),
        compression="tiff_lzw"
    )

    temporary.replace(path)

    with Image.open(path) as check:

        check.load()

        require(
            check.size == IMAGE_SIZE,
            "TIFF dimension verification failed"
        )

        resolution = check.info.get("dpi")

        require(
            resolution is not None,
            "TIFF DPI metadata missing"
        )

        require(
            all(
                abs(float(value) - DPI) <= 0.1
                for value in resolution
            ),
            "TIFF DPI verification failed"
        )

        require(
            check.tag_v2.get(259) == 5,
            "TIFF LZW verification failed"
        )

        return {
            "width_px": check.width,
            "height_px": check.height,
            "dpi": [
                float(value)
                for value in resolution
            ],
            "compression": "LZW",
            "displayed_chemical_records": (
                displayed_chemical
            ),
            "displayed_heavy_atom_overlaps": (
                displayed_overlaps
            )
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default="1AAP"
    )

    parser.add_argument(
        "--html-only",
        action="store_true"
    )

    args = parser.parse_args()

    start = perf_counter()

    for directory in (
        FIGURE_DIR,
        HTML_DIR,
        REPORT_DIR
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    report_path = (
        REPORT_DIR
        / f"{args.only}_gma_v2_report.json"
    )

    write_json(
        report_path,
        {"status": "RUNNING"}
    )

    print("=" * 75)
    print("MOLARCH GMA V2")
    print("=" * 75)

    model, digest = load_model(args.only)

    stem = model["complex"]

    print("Complex:", stem)

    print(
        "[RUNNING] Molecular scene construction",
        flush=True
    )

    scene = build_scene(model)

    print(
        "[PASS] Surface vertices:",
        len(scene["vertices"])
    )

    print(
        "[PASS] Surface faces:",
        len(scene["faces"])
    )

    html_path = (
        HTML_DIR / f"{stem}_GMA_V2.html"
    )

    print(
        "[RUNNING] Interactive HTML",
        flush=True
    )

    render_html(
        model,
        scene,
        html_path
    )

    require(
        html_path.stat().st_size > 0,
        "Empty HTML export"
    )

    print("[PASS] Interactive HTML")

    outputs = {
        "html": str(html_path)
    }

    tiff_qc = None

    if not args.html_only:

        tiff_path = (
            FIGURE_DIR
            / f"{stem}_GMA_V2.tiff"
        )

        print(
            "[RUNNING] 600 DPI TIFF",
            flush=True
        )

        tiff_qc = render_tiff(
            model,
            scene,
            tiff_path
        )

        outputs["tiff"] = str(tiff_path)

        print("[PASS] 600 DPI TIFF")

    report = {
        "complex": stem,
        "status": (
            "PASS_HTML_CANDIDATE"
            if args.html_only
            else "PASS_RENDER_CANDIDATE"
        ),
        "source_unified_sha256": digest,
        "publication_ready": False,
        "surface_method": (
            "Maximum Gaussian density isosurface"
        ),
        "surface_grid_spacing_A": GRID_SPACING,
        "surface_isovalue": DENSITY_LEVEL,
        "surface_vertices": len(scene["vertices"]),
        "surface_faces": len(scene["faces"]),
        "pocket_atoms": len(scene["pocket_atoms"]),
        "ligand_heavy_atoms": len(
            scene["ligand_heavy"]
        ),
        "ligand_heavy_bonds": len(
            scene["ligand_bonds"]
        ),
        "chemical_records_in_html": len(
            scene["edges"]
        ),
        "overlap_records_in_html": len(
            scene["overlaps"]
        ),
        "tiff_qc": tiff_qc,
        "outputs": outputs,
        "runtime_seconds": round(
            perf_counter() - start,
            4
        )
    }

    write_json(
        report_path,
        report
    )

    print("\n" + "=" * 75)

    print("GMA V2 RENDER SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print("\nReport:", report_path)

    return 0


if __name__ == "__main__":

    faulthandler.dump_traceback_later(
        180,
        repeat=False,
        exit=True
    )

    try:

        code = main()

    finally:

        faulthandler.cancel_dump_traceback_later()

    raise SystemExit(code)
