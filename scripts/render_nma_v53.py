
"""
MolArch NMA V5.3
Network Molecular Architecture.

Features:
- Validated atomic network policy
- Original molecular coordinates
- Separate peptide connectivity layer
- Green-white molecular surface
- Blue surface palette
- Embedded, hybrid, ribbon and atomic modes
- Smooth surface shading
- Configurable SSAO
- PBR
- Depth peeling
- FXAA / MSAA / SSAA
- Multi-directional lighting
- Wireframe
- Interaction annotations
- Residue labels
- Native interactive layer controls
- Standalone HTML
- High-resolution PNG and TIFF

Chemical classifications remain computational
candidates and require independent validation.
"""

import argparse
import sys
import json

from pathlib import Path
from collections import Counter
from time import perf_counter

import numpy as np
import pyvista as pv

from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from molarch.visualization.structure import (
    resolve_complex,
    load_protein_atoms,
    load_ligand,
    atom_coordinates,
    select_pocket,
)

from molarch.visualization.surfaces import (
    molecular_surface,
)

from molarch.visualization.secondary import (
    assign_secondary_structure,
)

from molarch.visualization.ribbons import (
    build_secondary_ribbons,
)

from molarch.visualization.integration import (
    load_unified_dataset,
    validate_scene_anchors,
)

from molarch.visualization.interaction_rendering import (
    dashed_tube,
    record_style,
)

from molarch.visualization.nma_v4.network_policy import (
    build_protein_network_policy,
)

from molarch.visualization.composition import (
    configure_molecular_camera,
)

from molarch.visualization.export import (
    capture_plotter,
    export_image_bundle,
    write_json_report,
    unique_run_id,
    sha256_file,
)


# NMA_V531_COMPATIBILITY_PATCH
from molarch.visualization.nma_v4.interaction_style import (
    compatible_record_style,
    validate_interaction_styles,
)


FIGURE_DIR = ROOT / "outputs/figures/nma53"

REPORT_DIR = ROOT / "outputs/reports/nma53"

HTML_DIR = ROOT / "outputs/html/nma53"


COLORS = {
    "ligand_carbon": "#FFD52A",
    "ligand_oxygen": "#D92E43",
    "ligand_nitrogen": "#2764C5",
    "ligand_sulfur": "#E8BF36",

    "protein_node": "#FFA21A",

    "ligand_bond": "#C59B24",
    "lp": "#1946B9",
    "pp": "#759BD9",
    "peptide": "#64748B",

    "surface": "#E2E7EB",
    "green": "#27B94D",
    "blue": "#468AC8",

    "ribbon": "#A0ACB9",
    "wireframe": "#748DA8",

    "text": "#203548",
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument("--only", default="1AAP")

    p.add_argument(
        "--mode",
        choices=[
            "embedded",
            "hybrid",
            "ribbon",
            "atomic",
        ],
        default="embedded",
    )

    p.add_argument(
        "--palette",
        choices=["contrast", "blue"],
        default="contrast",
    )

    p.add_argument(
        "--cutoff",
        type=float,
        default=5.0,
    )

    p.add_argument(
        "--protein-cutoff",
        type=float,
        default=4.0,
    )

    p.add_argument(
        "--context",
        type=float,
        default=10.0,
    )

    p.add_argument(
        "--spacing",
        type=float,
        default=0.22,
    )

    p.add_argument(
        "--azimuth",
        type=float,
        default=35.0,
    )

    p.add_argument(
        "--elevation",
        type=float,
        default=20.0,
    )

    p.add_argument(
        "--padding",
        type=float,
        default=1.15,
    )

    p.add_argument(
        "--surface-opacity",
        type=float,
        default=0.90,
    )

    p.add_argument(
        "--front-opacity",
        type=float,
        default=0.06,
    )

    p.add_argument(
        "--ribbon-opacity",
        type=float,
        default=0.55,
    )

    p.add_argument(
        "--node-scale",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--edge-scale",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--aa",
        choices=[
            "fxaa",
            "msaa",
            "ssaa",
            "none",
        ],
        default="fxaa",
    )

    p.add_argument(
        "--ao-radius",
        type=float,
        default=1.2,
    )

    p.add_argument(
        "--ao-bias",
        type=float,
        default=0.025,
    )

    p.add_argument(
        "--ao-kernel",
        type=int,
        default=128,
    )

    p.add_argument(
        "--roughness",
        type=float,
        default=0.45,
    )

    p.add_argument(
        "--metallic",
        type=float,
        default=0.0,
    )

    for flag, default in [
        ("ssao", True),
        ("pbr", False),
        ("depth-peeling", False),
        ("wireframe", False),
        ("lp", True),
        ("pp", True),
        ("peptide", True),
        ("chemical", True),
        ("sterics", True),
        ("markers", True),
        ("residue-labels", True),
        ("legend", True),
        ("html", False),
        ("interactive", False),
        ("preview", False),
    ]:

        p.add_argument(
            "--" + flag,
            action=argparse.BooleanOptionalAction,
            default=default,
        )

    return p.parse_args()


def validate_arguments(args):

    for key in [
        "cutoff",
        "protein_cutoff",
        "context",
        "spacing",
        "padding",
        "node_scale",
        "edge_scale",
        "ao_radius",
        "ao_kernel",
    ]:

        value = getattr(args, key)

        require(
            np.isfinite(value)
            and value > 0,
            f"Invalid parameter: {key}",
        )

    for key in [
        "surface_opacity",
        "front_opacity",
        "ribbon_opacity",
        "roughness",
        "metallic",
    ]:

        value = getattr(args, key)

        require(
            0 <= value <= 1,
            f"Invalid parameter: {key}",
        )

    require(
        args.padding >= 1.0,
        "Camera padding must be >= 1",
    )

    require(
        args.context >= args.cutoff,
        "Context must cover contact cutoff",
    )

    require(
        not (
            args.ssao
            and args.depth_peeling
        ),
        "Use separate SSAO and depth-peeling "
        "profiles in the current environment.",
    )

    require(
        not (
            args.depth_peeling
            and args.aa == "msaa"
        ),
        "Use FXAA or SSAA with depth peeling.",
    )


def setup_graphics(plotter, args):

    plotter.set_background("white")

    plotter.remove_all_lights()

    lighting = [
        ((4, 6, 8), 0.85),
        ((-5, 2, 4), 0.40),
        ((2, -5, 3), 0.30),
    ]

    for position, intensity in lighting:

        light = pv.Light(
            position=position,
            focal_point=(0, 0, 0),
            light_type="camera light",
            intensity=intensity,
        )

        plotter.add_light(light)

    if args.aa != "none":

        plotter.enable_anti_aliasing(
            args.aa
        )

    else:

        plotter.disable_anti_aliasing()

    if args.ssao:

        plotter.enable_ssao(
            radius=args.ao_radius,
            bias=args.ao_bias,
            kernel_size=args.ao_kernel,
            blur=True,
        )

    if args.depth_peeling:

        plotter.enable_depth_peeling(
            number_of_peels=100,
            occlusion_ratio=0.0,
        )

    plotter.enable_parallel_projection()

    plotter.hide_axes()

    return {
        "ssao_requested": args.ssao,
        "pbr_requested": args.pbr,
        "depth_peeling_requested":
            args.depth_peeling,
        "anti_aliasing": args.aa,
        "light_count": len(lighting),
        "orthographic_projection": True,
        "ao_radius": args.ao_radius,
        "ao_bias": args.ao_bias,
        "ao_kernel": args.ao_kernel,
    }


def material(args, surface=False):

    if args.pbr:

        return {
            "pbr": True,
            "metallic": args.metallic,
            "roughness": args.roughness,
        }

    return {
        "ambient": 0.24 if surface else 0.20,
        "diffuse": 0.72,
        "specular": 0.22 if surface else 0.35,
        "specular_power": 28,
    }


def register_actor(layers, name, actor):

    layers.setdefault(name, [])

    if actor is not None:

        layers[name].append(actor)


def add_sphere(
    plotter,
    layers,
    layer,
    xyz,
    radius,
    color,
    args,
):

    mesh = pv.Sphere(
        radius=radius,
        center=xyz,
        theta_resolution=32,
        phi_resolution=32,
    )

    actor = plotter.add_mesh(
        mesh,
        color=color,
        smooth_shading=True,
        **material(args),
    )

    register_actor(
        layers,
        layer,
        actor,
    )


def add_edge(
    plotter,
    layers,
    layer,
    start,
    end,
    radius,
    color,
    args,
    opacity=1.0,
):

    a = np.asarray(start, dtype=float)
    b = np.asarray(end, dtype=float)

    if np.linalg.norm(a - b) < 1e-10:

        raise RuntimeError(
            "Zero-length edge"
        )

    mesh = pv.Line(a, b).tube(
        radius=radius,
        n_sides=16,
        capping=True,
    )

    actor = plotter.add_mesh(
        mesh,
        color=color,
        opacity=opacity,
        smooth_shading=True,
        **material(args),
    )

    register_actor(
        layers,
        layer,
        actor,
    )


def element_color(element):

    return {
        "C": COLORS["ligand_carbon"],
        "O": COLORS["ligand_oxygen"],
        "N": COLORS["ligand_nitrogen"],
        "S": COLORS["ligand_sulfur"],
    }.get(element.upper(), "#BCC5CF")


def build_network(
    ligand,
    ligand_xyz,
    protein_atoms,
    protein_xyz,
    args,
):

    tree = cKDTree(ligand_xyz)

    neighbors = tree.query_ball_point(
        protein_xyz,
        r=args.cutoff,
    )

    protein_indices = [
        i for i, contacts in enumerate(neighbors)
        if contacts
    ]

    require(
        bool(protein_indices),
        "No contacting protein atoms",
    )

    lp_edges = []

    ligand_degree = Counter()

    protein_degree = Counter()

    for p_index in protein_indices:

        for l_index in sorted(
            neighbors[p_index]
        ):

            distance = float(
                np.linalg.norm(
                    ligand_xyz[l_index]
                    - protein_xyz[p_index]
                )
            )

            lp_edges.append({
                "ligand_index": int(l_index),
                "protein_index": int(p_index),
                "distance_A": distance,
            })

            ligand_degree[l_index] += 1

            protein_degree[p_index] += 1

    ll_edges = []

    for bond in ligand.GetBonds():

        ll_edges.append({
            "source_index":
                bond.GetBeginAtomIdx(),
            "target_index":
                bond.GetEndAtomIdx(),
            "bond_order":
                float(bond.GetBondTypeAsDouble()),
        })

    pp_layers, policy = (
        build_protein_network_policy(
            protein_atoms,
            protein_indices,
            cutoff=args.protein_cutoff,
        )
    )

    require(
        not pp_layers[
            "unresolved_short_distance"
        ],
        "Unresolved short-distance protein "
        "pairs require review.",
    )

    counts = policy["layer_counts"]

    report = {
        "ligand_nodes":
            len(ligand_xyz),

        "protein_nodes":
            len(protein_indices),

        "total_nodes":
            len(ligand_xyz)
            + len(protein_indices),

        "ligand_covalent_edges":
            len(ll_edges),

        "ligand_protein_edges":
            len(lp_edges),

        "protein_protein_edges":
            counts["protein_protein_proximity"],

        "probable_peptide_edges":
            counts["probable_peptide_connectivity"],

        "core_network_edges":
            len(ll_edges)
            + len(lp_edges)
            + counts["protein_protein_proximity"],

        "expanded_network_edges":
            len(ll_edges)
            + len(lp_edges)
            + counts["protein_protein_proximity"]
            + counts["probable_peptide_connectivity"],

        "policy": policy,
    }

    return {
        "protein_indices": protein_indices,
        "ligand_degree": ligand_degree,
        "protein_degree": protein_degree,
        "ll_edges": ll_edges,
        "lp_edges": lp_edges,
        "pp_layers": pp_layers,
        "report": report,
    }


def color_surface(
    surface,
    context_atoms,
    selected_residues,
    args,
):

    xyz = atom_coordinates(
        context_atoms
    )

    tree = cKDTree(xyz)

    _, nearest = tree.query(
        surface.points
    )

    mask = np.asarray([
        context_atoms[i].residue_key
        in selected_residues
        for i in nearest
    ])

    base = np.asarray(
        [226, 231, 235],
        dtype=np.uint8,
    )

    highlight = np.asarray(
        [39, 185, 77]
        if args.palette == "contrast"
        else [70, 138, 200],
        dtype=np.uint8,
    )

    rgb = np.tile(
        base,
        (surface.n_points, 1),
    )

    rgb[mask] = highlight

    surface.point_data["surface_rgb"] = rgb

    return int(mask.sum())


def add_surface(
    plotter,
    layers,
    context_atoms,
    selected_residues,
    ligand_xyz,
    network_xyz,
    args,
):

    print("[RUNNING] Building molecular surface")

    surface = molecular_surface(
        context_atoms,
        spacing=args.spacing,
        padding=3.0,
        smoothing_A=0.35,
        max_grid_points=16_000_000,
    )

    surface = surface.triangulate().clean()

    surface = surface.compute_normals(
        point_normals=True,
        cell_normals=False,
        consistent_normals=True,
        auto_orient_normals=True,
    )

    colored_vertices = color_surface(
        surface,
        context_atoms,
        selected_residues,
        args,
    )

    # Camera is established before classifying
    # front and rear surface faces.

    view_xyz = np.vstack([
        np.asarray(surface.points),
        network_xyz,
    ])

    configure_molecular_camera(
        plotter,
        ligand_xyz,
        view_xyz,
        tuple(plotter.window_size),
        padding=args.padding,
        azimuth=args.azimuth,
        elevation=args.elevation,
    )

    cells = surface.cell_centers().points

    camera_position = np.asarray(
        plotter.camera.position
    )

    focal_point = np.asarray(
        plotter.camera.focal_point
    )

    view = camera_position - focal_point

    view /= np.linalg.norm(view)

    tree = cKDTree(network_xyz)

    distance, nearest = tree.query(cells)

    anchors = network_xyz[nearest]

    depth = np.einsum(
        "ij,j->i",
        cells - anchors,
        view,
    )

    front_mask = (
        (depth > 0.0)
        & (distance <= 2.6)
    )

    back_indices = np.flatnonzero(
        ~front_mask
    )

    front_indices = np.flatnonzero(
        front_mask
    )

    surface_parts = [
        (
            "surface_context",
            back_indices,
            args.surface_opacity,
        ),
        (
            "surface_front",
            front_indices,
            args.front_opacity,
        ),
    ]

    for layer, indices, opacity in surface_parts:

        if len(indices) == 0:

            continue

        part = (
            surface
            .extract_cells(indices)
            .extract_surface(algorithm="dataset_surface")
            .triangulate()
        )

        if opacity > 0:

            actor = plotter.add_mesh(
                part,
                scalars="surface_rgb",
                rgb=True,
                opacity=opacity,
                smooth_shading=True,
                **material(
                    args,
                    surface=True,
                ),
            )

            register_actor(
                layers,
                layer,
                actor,
            )

    if args.wireframe:

        wire = surface.decimate(
            target_reduction=0.65
        )

        actor = plotter.add_mesh(
            wire,
            style="wireframe",
            color=COLORS["wireframe"],
            opacity=0.10,
            line_width=1,
        )

        register_actor(
            layers,
            "wireframe",
            actor,
        )

    report = {
        "vertices": surface.n_points,
        "faces": surface.n_cells,
        "colored_vertices": colored_vertices,
        "front_faces": len(front_indices),
        "context_faces": len(back_indices),
        "surface_type":
            "Smoothed geometric VDW envelope",
        "surface_exposure":
            "View-dependent face classification",
        "cavity_detection": False,
    }

    require(
        len(front_indices)
        + len(back_indices)
        == surface.n_cells,
        "Surface accounting mismatch",
    )

    return surface, report


def draw_network(
    plotter,
    layers,
    ligand,
    ligand_xyz,
    protein_xyz,
    network,
    args,
):

    print("[RUNNING] Drawing atomic network")

    # Geometric proximity is drawn separately
    # from covalent connectivity.

    if args.lp:

        for edge in network["lp_edges"]:

            i = edge["ligand_index"]
            j = edge["protein_index"]

            add_edge(
                plotter,
                layers,
                "lp_proximity",
                ligand_xyz[i],
                protein_xyz[j],
                0.034 * args.edge_scale,
                COLORS["lp"],
                args,
                opacity=0.78,
            )

    if args.pp:

        for edge in network["pp_layers"][
            "protein_protein_proximity"
        ]:

            add_edge(
                plotter,
                layers,
                "pp_proximity",
                edge["source_xyz"],
                edge["target_xyz"],
                0.025 * args.edge_scale,
                COLORS["pp"],
                args,
                opacity=0.58,
            )

    if args.peptide:

        for edge in network["pp_layers"][
            "probable_peptide_connectivity"
        ]:

            add_edge(
                plotter,
                layers,
                "peptide_candidates",
                edge["source_xyz"],
                edge["target_xyz"],
                0.055 * args.edge_scale,
                COLORS["peptide"],
                args,
            )

    for edge in network["ll_edges"]:

        add_edge(
            plotter,
            layers,
            "ligand_connectivity",
            ligand_xyz[edge["source_index"]],
            ligand_xyz[edge["target_index"]],
            0.085 * args.edge_scale,
            COLORS["ligand_bond"],
            args,
        )

    for i, xyz in enumerate(ligand_xyz):

        degree = network["ligand_degree"][i]

        radius = (
            0.19
            + 0.035 * np.sqrt(degree)
        ) * args.node_scale

        element = (
            ligand
            .GetAtomWithIdx(i)
            .GetSymbol()
        )

        add_sphere(
            plotter,
            layers,
            "ligand_nodes",
            xyz,
            radius,
            element_color(element),
            args,
        )

    for i in network["protein_indices"]:

        degree = network["protein_degree"][i]

        radius = (
            0.19
            + 0.065 * np.sqrt(degree)
        ) * args.node_scale

        add_sphere(
            plotter,
            layers,
            "protein_nodes",
            protein_xyz[i],
            radius,
            COLORS["protein_node"],
            args,
        )


def draw_interactions(
    plotter,
    layers,
    records,
    mappings,
    protein_atoms,
    protein_xyz,
    ligand_xyz,
    args,
):

    marker_points = []

    marker_text = []

    residue_points = {}

    displayed = []

    for number, (record, mapping) in enumerate(
        zip(records, mappings),
        start=1,
    ):

        kind = record["interaction_type"]

        is_warning = (
            kind == "geometric_overlap"
        )

        if is_warning and not args.sterics:

            continue

        if not is_warning and not args.chemical:

            continue

        start = ligand_xyz[
            mapping["ligand_index"]
        ]

        end = protein_xyz[
            mapping["protein_index"]
        ]

        style = compatible_record_style(record)

        mesh = dashed_tube(
            start,
            end,
            radius=style["radius"] * 1.15,
            dash_length=style["dash_length"],
            gap_length=style["gap_length"],
        )

        actor = plotter.add_mesh(
            mesh,
            color=style["color"],
            smooth_shading=True,
            **material(args),
        )

        register_actor(
            layers,
            (
                "steric_warnings"
                if is_warning
                else "chemical_candidates"
            ),
            actor,
        )

        marker_points.append(
            (start + end) / 2
        )

        marker_text.append(
            f"{number:02d}"
        )

        atom = protein_atoms[
            mapping["protein_index"]
        ]

        residue_points.setdefault(
            atom.label,
            [],
        ).append(end)

        displayed.append({
            "marker": f"{number:02d}",
            "interaction_id":
                record["interaction_id"],
            "interaction_type": kind,
            "protein_residue": atom.label,
            "distance_A":
                float(np.linalg.norm(start-end)),
        })

    if args.markers and marker_points:

        actor = plotter.add_point_labels(
            np.asarray(marker_points),
            marker_text,
            font_size=12,
            text_color=COLORS["text"],
            shape_color="white",
            shape_opacity=0.92,
            show_points=False,
            always_visible=True,
            margin=3,
        )

        register_actor(
            layers,
            "interaction_markers",
            actor,
        )

    if args.residue_labels and residue_points:

        center = ligand_xyz.mean(axis=0)

        points = []

        labels = []

        for label, coordinates in (
            residue_points.items()
        ):

            point = np.mean(
                coordinates,
                axis=0,
            )

            direction = point - center

            length = np.linalg.norm(direction)

            if length > 1e-10:

                point = (
                    point
                    + 0.7 * direction / length
                )

            points.append(point)
            labels.append(label)

        actor = plotter.add_point_labels(
            np.asarray(points),
            labels,
            font_size=13,
            text_color=COLORS["text"],
            shape_color="white",
            shape_opacity=0.92,
            show_points=False,
            always_visible=True,
        )

        register_actor(
            layers,
            "residue_labels",
            actor,
        )

    return displayed


def add_legend(plotter, args):

    entries = [
        ["Ligand carbon", COLORS["ligand_carbon"]],
        ["Protein node", COLORS["protein_node"]],
        ["Ligand oxygen", COLORS["ligand_oxygen"]],
        ["Ligand connectivity", COLORS["ligand_bond"]],
    ]

    if args.lp:

        entries.append(
            ["L-P proximity", COLORS["lp"]]
        )

    if args.pp:

        entries.append(
            ["P-P proximity", COLORS["pp"]]
        )

    if args.peptide:

        entries.append(
            [
                "Peptide candidate",
                COLORS["peptide"],
            ]
        )

    if args.chemical:

        entries.extend([
            ["H-bond candidate", "#32965D"],
            ["Hydrophobic candidate", "#D39B32"],
        ])

    if args.sterics:

        entries.append(
            ["Overlap warning", "#D94848"]
        )

    if args.mode in ["embedded", "hybrid"]:

        entries.append([
            "Selected residue surface",
            (
                COLORS["green"]
                if args.palette == "contrast"
                else COLORS["blue"]
            ),
        ])

    plotter.add_legend(
        entries,
        bcolor="white",
        border=False,
        size=(0.25, 0.32),
        loc="lower right",
        face="rectangle",
    )


def add_native_controls(plotter, layers):

    for index, (name, actors) in enumerate(
        layers.items()
    ):

        def callback(state, group=actors):

            for actor in group:

                actor.SetVisibility(
                    bool(state)
                )

            plotter.render()

        y = 15 + index * 25

        plotter.add_checkbox_button_widget(
            callback,
            value=True,
            position=(10, y),
            size=20,
            border_size=1,
            color_on="#248C50",
            color_off="#A7B0BA",
        )

        plotter.add_text(
            name.replace("_", " "),
            position=(35, y),
            font_size=9,
            color=COLORS["text"],
        )


def main():

    started = perf_counter()

    args = parse_args()

    validate_arguments(args)

    for directory in [
        FIGURE_DIR,
        REPORT_DIR,
        HTML_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    print("[RUNNING] Loading molecular structure")

    stem, protein_path, ligand_path = (
        resolve_complex(ROOT, args.only)
    )

    protein_atoms = load_protein_atoms(
        protein_path
    )

    protein_xyz = atom_coordinates(
        protein_atoms
    )

    ligand, ligand_xyz = load_ligand(
        ligand_path
    )

    original_ligand = ligand_xyz.copy()

    original_protein = protein_xyz.copy()

    dataset, sources = load_unified_dataset(
        ROOT,
        stem,
    )

    records, mappings, anchor_report = (
        validate_scene_anchors(
            dataset,
            ligand,
            protein_atoms,
            mode="combined",
        )
    )

    style_report = validate_interaction_styles(records)
    print("[PASS] Interaction style contract:", style_report["validated_records"])

    network = build_network(
        ligand,
        ligand_xyz,
        protein_atoms,
        protein_xyz,
        args,
    )

    for mapping in mappings:

        require(
            mapping["protein_index"]
            in network["protein_indices"],
            "Interaction anchor falls outside "
            "the selected contact network.",
        )

    selected_residues = {
        protein_atoms[
            mapping["protein_index"]
        ].residue_key
        for mapping in mappings
    }

    context_atoms = select_pocket(
        protein_atoms,
        ligand_xyz,
        cutoff=args.context,
        whole_residues=True,
    )

    network_xyz = np.vstack([
        ligand_xyz,
        protein_xyz[
            network["protein_indices"]
        ],
    ])

    size = (
        (1600, 1200)
        if args.preview
        else (4800, 3600)
    )

    plotter = pv.Plotter(
        off_screen=not args.interactive,
        window_size=size,
    )

    layers = {}

    surface_report = None

    ribbon_report = None

    run_id = unique_run_id()

    basename = (
        f"{args.only}_NMA53_"
        f"{args.mode}_"
        f"{args.cutoff:g}_"
        f"{run_id}"
    )

    html_result = None

    try:

        graphics = setup_graphics(
            plotter,
            args,
        )

        fit_points = [network_xyz]

        if args.mode in [
            "embedded",
            "hybrid",
        ]:

            surface, surface_report = (
                add_surface(
                    plotter,
                    layers,
                    context_atoms,
                    selected_residues,
                    ligand_xyz,
                    network_xyz,
                    args,
                )
            )

            fit_points.append(
                np.asarray(surface.points)
            )

        if args.mode in [
            "hybrid",
            "ribbon",
        ]:

            assignments, ribbon_report = (
                assign_secondary_structure(
                    protein_path
                )
            )

            ribbons = build_secondary_ribbons(
                protein_atoms,
                assignments,
            )

            for ribbon in ribbons:

                mesh = ribbon["mesh"]

                actor = plotter.add_mesh(
                    mesh,
                    color=COLORS["ribbon"],
                    opacity=args.ribbon_opacity,
                    smooth_shading=True,
                    **material(args),
                )

                register_actor(
                    layers,
                    "protein_ribbons",
                    actor,
                )

                fit_points.append(
                    np.asarray(mesh.points)
                )

        draw_network(
            plotter,
            layers,
            ligand,
            ligand_xyz,
            protein_xyz,
            network,
            args,
        )

        displayed = draw_interactions(
            plotter,
            layers,
            records,
            mappings,
            protein_atoms,
            protein_xyz,
            ligand_xyz,
            args,
        )

        # Keep the camera used for surface
        # exposure classification in embedded
        # and hybrid modes.

        if args.mode not in [
            "embedded",
            "hybrid",
        ]:

            configure_molecular_camera(
                plotter,
                ligand_xyz,
                np.vstack(fit_points),
                size,
                padding=args.padding,
                azimuth=args.azimuth,
                elevation=args.elevation,
            )

        plotter.reset_camera_clipping_range()

        if args.legend:

            add_legend(plotter, args)

        plotter.add_text(
            f"MolArch NMA V5.3 | {args.only}",
            position="upper_left",
            font_size=15,
            color=COLORS["text"],
        )

        plotter.hide_axes()

        print("[RUNNING] Capturing molecular scene")

        pixels, capture = capture_plotter(
            plotter,
            expected_size=size,
        )

        graphics["depth_peeling_used"] = bool(
            plotter.renderer
            .GetLastRenderingUsedDepthPeeling()
        )

        graphics["layer_actor_counts"] = {
            name: len(actors)
            for name, actors in layers.items()
        }

        if args.html:

            html_path = HTML_DIR / (
                basename + ".html"
            )

            try:

                plotter.export_html(
                    str(html_path)
                )

                require(
                    html_path.is_file()
                    and html_path.stat().st_size > 0,
                    "Empty HTML export",
                )

                html_result = {
                    "status": "HTML_EXPORTED",
                    "path": str(html_path),
                    "sha256": sha256_file(
                        html_path
                    ),
                    "browser_validation_pending":
                        True,
                }

            except Exception as error:

                html_result = {
                    "status": "HTML_EXPORT_FAILED",
                    "error": str(error),
                }

        if args.interactive:

            add_native_controls(
                plotter,
                layers,
            )

            plotter.show(
                auto_close=False
            )

    finally:

        plotter.close()

    require(
        np.array_equal(
            original_ligand,
            ligand_xyz,
        ),
        "Ligand coordinates changed",
    )

    require(
        np.array_equal(
            original_protein,
            protein_xyz,
        ),
        "Protein coordinates changed",
    )

    print("[RUNNING] Exporting PNG and TIFF")

    output = export_image_bundle(
        pixels,
        FIGURE_DIR,
        basename,
        dpi=600,
    )

    require(
        output.get("status") == "PASS_IMAGE_EXPORT",
        "Image export validation failed",
    )

    report = {
        "status": "PASS_NMA_V53_RENDER",

        "complex": stem,

        "mode": args.mode,

        "palette": args.palette,

        "preview": args.preview,

        "parameters": vars(args),

        "network": network["report"],

        "source_validation": sources,

        "anchor_validation": anchor_report,

        "surface": surface_report,

        "secondary_structure": ribbon_report,

        "graphics": graphics,

        "interaction_style_validation": style_report,

        "displayed_interactions": displayed,

        "interaction_record_count":
            len(displayed),

        "coordinate_displacement_A": 0.0,

        "capture": capture,

        "export": output,

        "html": html_result,

        "publication_ready": False,

        "visual_acceptance": False,

        "topology_independently_validated":
            False,

        "cross_version_edge_identity_validated":
            False,

        "runtime_seconds": round(
            perf_counter() - started,
            4,
        ),
    }

    report_path = REPORT_DIR / (
        basename + ".json"
    )

    latest_path = REPORT_DIR / (
        f"{args.only}_NMA53_"
        f"{args.mode}_latest.json"
    )

    write_json_report(
        report_path,
        report,
    )

    write_json_report(
        latest_path,
        report,
    )

    print("=" * 70)

    print(report["status"])

    print(
        json.dumps(
            network["report"],
            indent=2,
        )
    )

    print("Interactions:", len(displayed))

    print("Coordinates preserved: True")

    print("Graphics:", graphics)

    print("Export:", output)

    print("Report:", report_path)

    print("=" * 70)


if __name__ == "__main__":

    main()
