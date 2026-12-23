
"""
MolArch NMA V2
Network Molecular Architecture

Features:
    - Unified molecular backend
    - Hydrogen-inclusive multigraph
    - Heavy-atom visualization
    - Chemical interaction layers
    - Geometric contact layer
    - Steric overlap layer
    - Residue-level aggregation
    - GraphML and JSON export
    - Node and edge CSV export
    - Network topology metrics
    - Interactive standalone HTML
    - 600 DPI LZW TIFF

Usage:
    python renderers/nma_v2.py --only 1AAP
    python renderers/nma_v2.py --only 1AAP --html-only
"""

from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter

import argparse
import hashlib
import json
import faulthandler

import numpy as np
import pandas as pd
import networkx as nx

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

import plotly.graph_objects as go

from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

NETWORK_DIR = ROOT / "outputs/intermediate/networks"

FIGURE_DIR = ROOT / "outputs/figures/nma_v2"

HTML_DIR = ROOT / "outputs/html/nma_v2"

REPORT_DIR = ROOT / "outputs/reports/nma_v2"

DPI = 600

FIGURE_SIZE = (8, 6)

IMAGE_SIZE = (4800, 3600)

LAYOUT_SEED = 42

ELEMENT_COLORS = {
    "C": "#C99A47",
    "O": "#D75B5B",
    "N": "#497FC5",
    "H": "#C7CED6",
    "S": "#D6A044",
    "P": "#E18B42"
}

LAYER_COLORS = {
    "Covalent": "#A98039",
    "GeometricContact": "#9CA3AF",
    "Hydrophobic": "#D6A044",
    "HBAcceptor": "#168C70",
    "HBDonor": "#168C70",
    "VdWContact": "#7896B5",
    "PiStacking": "#8658B5",
    "StericOverlap": "#D1495B"
}

RESIDUE_COLOR = "#52697D"

PRIMARY_CHEMICAL_TYPES = {
    "Hydrophobic",
    "HBAcceptor",
    "HBDonor",
    "PiStacking",
    "FaceToFace",
    "EdgeToFace",
    "CationPi",
    "PiCation",
    "Anionic",
    "Cationic",
    "XBAcceptor",
    "XBDonor",
    "MetalAcceptor",
    "MetalDonor"
}


# ============================================================
# UTILITIES
# ============================================================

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

    temporary = path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def graphml_value(value):

    if value is None:
        return ""

    if isinstance(value, (str, bool, int, float)):
        return value

    return json.dumps(
        value,
        allow_nan=False
    )


def safe_attributes(attributes):

    return {
        key: graphml_value(value)
        for key, value in attributes.items()
    }


def residue_label(residue_id):

    parts = residue_id.split(":")

    if len(parts) >= 3:

        chain, name, number = parts[:3]

        insertion = (
            parts[3]
            if len(parts) > 3
            else ""
        )

        return (
            f"{name}{number}"
            f"{insertion}.{chain}"
        )

    return residue_id


# ============================================================
# LOAD VERIFIED MOLECULAR MODEL
# ============================================================

def load_model(prefix):

    unified_report = load_json(
        ROOT
        / "outputs/reports/unified"
        / f"{prefix}_unified_report.json"
    )

    geometry_report = load_json(
        ROOT
        / "outputs/reports/geometry"
        / f"{prefix}_geometry_reconciliation.json"
    )

    require(
        unified_report["renderer_data_ready"],
        "Unified molecular backend not ready"
    )

    require(
        geometry_report["renderer_candidate_ready"],
        "Geometry reconciliation not passed"
    )

    path = Path(
        unified_report["outputs"]["unified_json"]
    )

    digest = sha256_file(path)

    require(
        digest == unified_report["unified_sha256"],
        "Unified model hash mismatch"
    )

    require(
        digest == geometry_report["unified_sha256"],
        "Geometry report belongs to another model"
    )

    model = load_json(path)

    require(
        "geometric_contacts" in model,
        "Unified schema missing geometric_contacts"
    )

    require(
        isinstance(
            model["geometric_contacts"],
            list
        ),
        "Unexpected geometric contact schema"
    )

    return model, digest


# ============================================================
# MULTILAYER GRAPH CONSTRUCTION
# ============================================================

def build_graph(model):

    graph = nx.MultiGraph()

    graph.graph.update({
        "complex": model["complex"],
        "schema_version": "2.0.0",
        "publication_ready": False,
        "network_type": (
            "Ligand atom to protein residue multigraph"
        )
    })

    ligand_lookup = {
        atom["atom_id"]: atom
        for atom in model["ligand"]["atoms"]
    }

    protein_lookup = {
        atom["atom_id"]: atom
        for atom in model["protein"]["atoms"]
    }

    for atom_id, atom in ligand_lookup.items():

        position = atom["coordinates_A"]

        graph.add_node(
            atom_id,
            node_type="ligand_atom",
            element=atom["element"],
            is_heavy=bool(atom["is_heavy"]),
            label=atom_id,
            x_A=float(position[0]),
            y_A=float(position[1]),
            z_A=float(position[2])
        )

    def add_residue(protein_atom):

        residue_id = protein_atom["residue_id"]

        node_id = f"R:{residue_id}"

        if node_id not in graph:

            graph.add_node(
                node_id,
                node_type="protein_residue",
                residue_id=residue_id,
                label=residue_label(residue_id),
                is_heavy=False
            )

        return node_id

    # --------------------------------------------------------
    # Layer 1: Covalent topology
    # --------------------------------------------------------

    for index, bond in enumerate(
        model["ligand"]["bonds"],
        start=1
    ):

        a = bond["begin_atom_id"]

        b = bond["end_atom_id"]

        require(
            a in ligand_lookup
            and b in ligand_lookup,
            "Invalid covalent bond reference"
        )

        graph.add_edge(
            a,
            b,
            key=f"BOND_{index:06d}",
            layer="covalent",
            interaction_type="Covalent",
            bond_order=bond["bond_order"],
            heavy_atom_bond=bool(
                bond["heavy_atom_bond"]
            ),
            overlap_review=False
        )

    # --------------------------------------------------------
    # Layer 2: Geometric contacts
    # --------------------------------------------------------

    for index, record in enumerate(
        model["geometric_contacts"],
        start=1
    ):

        ligand_id = record["ligand_atom_id"]

        protein_id = record["protein_atom_id"]

        require(
            ligand_id in ligand_lookup,
            "Unknown geometric ligand atom"
        )

        require(
            protein_id in protein_lookup,
            "Unknown geometric protein atom"
        )

        protein_atom = protein_lookup[
            protein_id
        ]

        residue_node = add_residue(
            protein_atom
        )

        graph.add_edge(
            ligand_id,
            residue_node,
            key=f"GEO_{index:06d}",
            layer="geometric",
            interaction_type="GeometricContact",
            protein_atom_id=protein_id,
            protein_atom_name=protein_atom[
                "atom_name"
            ],
            distance_A=float(
                record["distance_A"]
            ),
            overlap_review=False
        )

    # --------------------------------------------------------
    # Layer 3: Chemical interactions
    # --------------------------------------------------------

    for record in model[
        "chemical_interactions"
    ]:

        ligand_id = record["ligand_atom_id"]

        protein_id = record["protein_atom_id"]

        require(
            ligand_id in ligand_lookup,
            "Unknown chemical ligand atom"
        )

        require(
            protein_id in protein_lookup,
            "Unknown chemical protein atom"
        )

        protein_atom = protein_lookup[
            protein_id
        ]

        residue_node = add_residue(
            protein_atom
        )

        graph.add_edge(
            ligand_id,
            residue_node,
            key=record["interaction_id"],
            layer="chemical",
            interaction_type=record[
                "interaction_type"
            ],
            protein_atom_id=protein_id,
            protein_atom_name=protein_atom[
                "atom_name"
            ],
            distance_A=float(
                record["distance_A"]
            ),
            overlap_review=(
                record["interpretation"]
                == "REVIEW_POTENTIAL_OVERLAP"
            ),
            geometry=json.dumps(
                record.get("geometry", {}),
                allow_nan=False
            )
        )

    # --------------------------------------------------------
    # Layer 4: Potential steric overlaps
    # --------------------------------------------------------

    for record in model["steric_overlaps"]:

        ligand_id = record["ligand_atom_id"]

        protein_id = record["protein_atom_id"]

        require(
            ligand_id in ligand_lookup,
            "Unknown overlap ligand atom"
        )

        require(
            protein_id in protein_lookup,
            "Unknown overlap protein atom"
        )

        protein_atom = protein_lookup[
            protein_id
        ]

        residue_node = add_residue(
            protein_atom
        )

        graph.add_edge(
            ligand_id,
            residue_node,
            key=record["overlap_id"],
            layer="steric",
            interaction_type="StericOverlap",
            protein_atom_id=protein_id,
            protein_atom_name=protein_atom[
                "atom_name"
            ],
            distance_A=float(
                record["distance_A"]
            ),
            vdw_overlap_A=float(
                record["vdw_overlap_A"]
            ),
            severity=record["severity"],
            heavy_heavy_pair=bool(
                record["heavy_heavy_pair"]
            ),
            generated_hydrogen_involved=bool(
                record[
                    "generated_hydrogen_involved"
                ]
            ),
            overlap_review=True
        )

    return graph


# ============================================================
# GRAPH VALIDATION
# ============================================================

def validate_graph(graph, model):

    layers = Counter(
        data["layer"]
        for _, _, data in graph.edges(
            data=True
        )
    )

    summary = model["summary"]

    expected = {
        "covalent": summary["ligand_bonds"],
        "geometric": summary["geometric_contacts"],
        "chemical": summary["chemical_interactions"],
        "steric": summary["potential_overlap_pairs"]
    }

    for layer, count in expected.items():

        require(
            layers[layer] == count,
            f"{layer} edge count mismatch"
        )

    ligand_nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data["node_type"] == "ligand_atom"
    ]

    residue_nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data["node_type"] == "protein_residue"
    ]

    heavy_nodes = [
        node
        for node in ligand_nodes
        if graph.nodes[node]["is_heavy"]
    ]

    require(
        len(ligand_nodes)
        == summary["ligand_atoms"],
        "Ligand node count mismatch"
    )

    require(
        len(heavy_nodes)
        == summary["ligand_heavy_atoms"],
        "Ligand heavy-node count mismatch"
    )

    require(
        nx.number_of_selfloops(graph) == 0,
        "Unexpected self-loop"
    )

    edge_ids = [
        key
        for _, _, key in graph.edges(
            keys=True
        )
    ]

    require(
        len(edge_ids) == len(set(edge_ids)),
        "Duplicate network edge identifiers"
    )

    for a, b, key, data in graph.edges(
        keys=True,
        data=True
    ):

        if data["layer"] == "covalent":

            require(
                graph.nodes[a]["node_type"]
                == "ligand_atom"
                and graph.nodes[b]["node_type"]
                == "ligand_atom",
                f"Invalid covalent endpoints: {key}"
            )

        else:

            types = {
                graph.nodes[a]["node_type"],
                graph.nodes[b]["node_type"]
            }

            require(
                types == {
                    "ligand_atom",
                    "protein_residue"
                },
                f"Invalid interaction endpoints: {key}"
            )

            require(
                np.isfinite(
                    data["distance_A"]
                )
                and data["distance_A"] > 0,
                f"Invalid distance: {key}"
            )

    chemical_counts = Counter(
        data["interaction_type"]
        for _, _, data in graph.edges(
            data=True
        )
        if data["layer"] == "chemical"
    )

    require(
        dict(chemical_counts)
        == summary["chemical_interaction_counts"],
        "Chemical type count mismatch"
    )

    return {
        "ligand_nodes": len(ligand_nodes),
        "ligand_heavy_nodes": len(heavy_nodes),
        "ligand_hydrogen_nodes": (
            len(ligand_nodes)
            - len(heavy_nodes)
        ),
        "protein_residue_nodes": len(
            residue_nodes
        ),
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "edge_layers": dict(layers),
        "chemical_counts": dict(
            chemical_counts
        ),
        "connected_components": (
            nx.number_connected_components(graph)
        ),
        "isolated_nodes": len(
            list(nx.isolates(graph))
        ),
        "self_loops": nx.number_of_selfloops(
            graph
        )
    }


# ============================================================
# HEAVY-ATOM VISUALIZATION PROJECTION
# ============================================================

def create_heavy_projection(graph):

    projected = nx.MultiGraph()

    hydrogen_parents = {}

    for node, data in graph.nodes(data=True):

        if (
            data["node_type"]
            == "protein_residue"
            or data["is_heavy"]
        ):

            projected.add_node(
                node,
                **dict(data)
            )

        elif data["element"] == "H":

            parents = []

            for neighbor in graph.neighbors(node):

                neighbor_data = graph.nodes[
                    neighbor
                ]

                if not neighbor_data.get(
                    "is_heavy", False
                ):
                    continue

                edges = graph.get_edge_data(
                    node,
                    neighbor
                )

                if any(
                    edge["layer"] == "covalent"
                    for edge in edges.values()
                ):

                    parents.append(neighbor)

            require(
                len(parents) == 1,
                f"Invalid hydrogen parent: {node}"
            )

            hydrogen_parents[node] = parents[0]

    for a, b, key, data in graph.edges(
        keys=True,
        data=True
    ):

        if data["layer"] == "covalent":

            if a in projected and b in projected:

                projected.add_edge(
                    a,
                    b,
                    key=key,
                    **dict(data)
                )

            continue

        new_a = hydrogen_parents.get(a, a)

        new_b = hydrogen_parents.get(b, b)

        require(
            new_a in projected
            and new_b in projected,
            f"Projection failed for {key}"
        )

        attributes = dict(data)

        attributes["original_source"] = a

        attributes["original_target"] = b

        attributes["hydrogen_projected"] = (
            a != new_a or b != new_b
        )

        projected.add_edge(
            new_a,
            new_b,
            key=key,
            **attributes
        )

    return projected, hydrogen_parents


# ============================================================
# NETWORK METRICS
# ============================================================

def calculate_metrics(graph):

    # Exclude steric overlaps from the candidate
    # interaction topology used for centrality.
    # Collapse parallel edges into unweighted
    # adjacency relationships.

    simple = nx.Graph()

    simple.add_nodes_from(
        graph.nodes(data=True)
    )

    for a, b, data in graph.edges(data=True):

        if data["layer"] == "steric":
            continue

        simple.add_edge(a, b)

    betweenness = nx.betweenness_centrality(
        simple,
        normalized=True
    )

    closeness = nx.closeness_centrality(
        simple
    )

    degree = nx.degree_centrality(
        simple
    )

    rows = []

    for node, data in graph.nodes(data=True):

        counts = Counter()

        for _, _, edge in graph.edges(
            node,
            data=True
        ):

            counts[edge["layer"]] += 1

        rows.append({
            "node_id": node,
            "label": data["label"],
            "node_type": data["node_type"],
            "unique_neighbors": simple.degree(node),
            "multigraph_degree": graph.degree(node),
            "degree_centrality": degree[node],
            "betweenness_centrality": (
                betweenness[node]
            ),
            "closeness_centrality": closeness[node],
            "covalent_edges": counts["covalent"],
            "geometric_edges": counts["geometric"],
            "chemical_edges": counts["chemical"],
            "steric_edges": counts["steric"]
        })

    return pd.DataFrame(rows)


def aggregate_residues(graph):

    rows = []

    for node, attributes in graph.nodes(
        data=True
    ):

        if (
            attributes["node_type"]
            != "protein_residue"
        ):
            continue

        layers = Counter()

        chemistry = Counter()

        distances = []

        heavy_overlaps = 0

        overlap_review_chemical = 0

        for _, _, edge in graph.edges(
            node,
            data=True
        ):

            layer = edge["layer"]

            layers[layer] += 1

            if layer == "geometric":

                distances.append(
                    edge["distance_A"]
                )

            elif layer == "chemical":

                chemistry[
                    edge["interaction_type"]
                ] += 1

                if edge["overlap_review"]:

                    overlap_review_chemical += 1

            elif layer == "steric":

                if edge["heavy_heavy_pair"]:

                    heavy_overlaps += 1

        row = {
            "residue_id": attributes[
                "residue_id"
            ],
            "residue_label": attributes[
                "label"
            ],
            "geometric_contacts": layers[
                "geometric"
            ],
            "chemical_interactions": layers[
                "chemical"
            ],
            "potential_overlaps": layers[
                "steric"
            ],
            "heavy_atom_overlaps": heavy_overlaps,
            "chemical_overlap_review": (
                overlap_review_chemical
            ),
            "minimum_geometric_distance_A": (
                min(distances)
                if distances
                else None
            )
        }

        for kind, count in chemistry.items():

            row[kind] = count

        rows.append(row)

    frame = pd.DataFrame(rows)

    if not frame.empty:

        interaction_columns = [
            column
            for column in frame.columns
            if column not in {
                "residue_id",
                "residue_label",
                "minimum_geometric_distance_A"
            }
        ]

        frame[interaction_columns] = (
            frame[interaction_columns]
            .fillna(0)
            .astype(int)
        )

        frame = frame.sort_values(
            [
                "chemical_interactions",
                "geometric_contacts"
            ],
            ascending=False
        )

    return frame


# ============================================================
# DETERMINISTIC NETWORK LAYOUT
# ============================================================

def create_layout(graph):

    ligand_nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data["node_type"] == "ligand_atom"
    ]

    residue_nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data["node_type"] == "protein_residue"
    ]

    ligand_graph = nx.Graph()

    ligand_graph.add_nodes_from(ligand_nodes)

    for a, b, data in graph.edges(data=True):

        if data["layer"] == "covalent":

            ligand_graph.add_edge(a, b)

    positions = nx.spring_layout(
        ligand_graph,
        seed=LAYOUT_SEED,
        iterations=400,
        scale=1.0
    )

    residue_angles = []

    for residue in residue_nodes:

        neighbors = [
            positions[node]
            for node in graph.neighbors(residue)
            if node in positions
        ]

        if neighbors:

            center = np.mean(
                neighbors,
                axis=0
            )

            angle = float(
                np.arctan2(
                    center[1],
                    center[0]
                )
            )

        else:

            angle = 0.0

        residue_angles.append(
            (angle, residue)
        )

    residue_angles.sort()

    if residue_angles:

        start_angle = residue_angles[0][0]

        angles = np.linspace(
            start_angle,
            start_angle + 2 * np.pi,
            len(residue_angles),
            endpoint=False
        )

        for angle, (_, residue) in zip(
            angles,
            residue_angles
        ):

            positions[residue] = np.array([
                1.75 * np.cos(angle),
                1.75 * np.sin(angle)
            ])

    return positions


# ============================================================
# NETWORK EXPORTS
# ============================================================

def export_network(
    graph,
    projected,
    metrics,
    residues,
    positions,
    stem,
    digest
):

    graphml_path = (
        NETWORK_DIR
        / f"{stem}_NMA_V2.graphml"
    )

    clean_graph = nx.MultiGraph()

    clean_graph.graph.update(
        safe_attributes(graph.graph)
    )

    for node, data in graph.nodes(data=True):

        clean_graph.add_node(
            node,
            **safe_attributes(data)
        )

    for a, b, key, data in graph.edges(
        keys=True,
        data=True
    ):

        clean_graph.add_edge(
            a,
            b,
            key=key,
            **safe_attributes(data)
        )

    nx.write_graphml(
        clean_graph,
        graphml_path
    )

    restored = nx.read_graphml(
        graphml_path,
        force_multigraph=True
    )

    require(
        restored.number_of_nodes()
        == graph.number_of_nodes(),
        "GraphML node round-trip failure"
    )

    require(
        restored.number_of_edges()
        == graph.number_of_edges(),
        "GraphML edge round-trip failure"
    )

    require(
        set(restored.nodes)
        == set(graph.nodes),
        "GraphML node identity failure"
    )

    original_edges = {
        (frozenset((a, b)), str(key))
        for a, b, key in graph.edges(
            keys=True
        )
    }

    restored_edges = {
        (frozenset((a, b)), str(key))
        for a, b, key in restored.edges(
            keys=True
        )
    }

    require(
        original_edges == restored_edges,
        "GraphML edge identity failure"
    )

    nodes = [
        {
            "node_id": node,
            **dict(data)
        }
        for node, data in graph.nodes(
            data=True
        )
    ]

    edges = [
        {
            "source": a,
            "target": b,
            "edge_id": key,
            **dict(data)
        }
        for a, b, key, data in graph.edges(
            keys=True,
            data=True
        )
    ]

    node_path = (
        NETWORK_DIR
        / f"{stem}_NMA_V2_nodes.csv"
    )

    edge_path = (
        NETWORK_DIR
        / f"{stem}_NMA_V2_edges.csv"
    )

    metrics_path = (
        NETWORK_DIR
        / f"{stem}_NMA_V2_metrics.csv"
    )

    residue_path = (
        NETWORK_DIR
        / f"{stem}_NMA_V2_residues.csv"
    )

    json_path = (
        NETWORK_DIR
        / f"{stem}_NMA_V2.json"
    )

    pd.DataFrame(nodes).to_csv(
        node_path,
        index=False
    )

    pd.DataFrame(edges).to_csv(
        edge_path,
        index=False
    )

    metrics.to_csv(
        metrics_path,
        index=False
    )

    residues.to_csv(
        residue_path,
        index=False
    )

    payload = {
        "complex": stem,
        "source_unified_sha256": digest,
        "publication_ready": False,
        "nodes": nodes,
        "edges": edges,
        "visualization_projection": {
            "nodes": [
                {
                    "node_id": node,
                    **dict(data),
                    "layout_xy": (
                        positions[node].tolist()
                    )
                }
                for node, data
                in projected.nodes(data=True)
            ],
            "edges": [
                {
                    "source": a,
                    "target": b,
                    "edge_id": key,
                    **dict(data)
                }
                for a, b, key, data
                in projected.edges(
                    keys=True,
                    data=True
                )
            ]
        }
    }

    write_json(json_path, payload)

    restored_json = load_json(json_path)

    require(
        len(restored_json["nodes"])
        == graph.number_of_nodes(),
        "JSON node count mismatch"
    )

    require(
        len(restored_json["edges"])
        == graph.number_of_edges(),
        "JSON edge count mismatch"
    )

    return {
        "graphml": str(graphml_path),
        "nodes_csv": str(node_path),
        "edges_csv": str(edge_path),
        "metrics_csv": str(metrics_path),
        "residues_csv": str(residue_path),
        "network_json": str(json_path)
    }


# ============================================================
# VISUALIZATION UTILITIES
# ============================================================

def edge_group(data):

    layer = data["layer"]

    kind = data["interaction_type"]

    if layer == "steric":

        if data["heavy_heavy_pair"]:

            return "Heavy-atom overlap"

        return "Hydrogen-related overlap"

    if (
        layer == "chemical"
        and data["overlap_review"]
    ):

        return f"{kind} - overlap review"

    return kind


def edge_color(data):

    if data["overlap_review"]:

        return LAYER_COLORS[
            "StericOverlap"
        ]

    return LAYER_COLORS.get(
        data["interaction_type"],
        "#8658B5"
    )


def default_visible(data):

    if data["layer"] == "covalent":

        return True

    if data["layer"] == "steric":

        return data["heavy_heavy_pair"]

    if data["layer"] == "chemical":

        return (
            data["interaction_type"]
            in PRIMARY_CHEMICAL_TYPES
        )

    return False


def curve_points(a, b, curvature):

    a = np.asarray(a, dtype=float)

    b = np.asarray(b, dtype=float)

    delta = b - a

    perpendicular = np.array([
        -delta[1],
        delta[0]
    ])

    control = (
        (a + b) / 2
        + curvature * perpendicular
    )

    t = np.linspace(0, 1, 24)[:, None]

    return (
        (1 - t) ** 2 * a
        + 2 * (1 - t) * t * control
        + t ** 2 * b
    )


# ============================================================
# INTERACTIVE HTML
# ============================================================

def render_html(
    graph,
    positions,
    metrics,
    path,
    stem
):

    figure = go.Figure()

    parallel_edges = defaultdict(list)

    for a, b, key, data in graph.edges(
        keys=True,
        data=True
    ):

        pair = tuple(sorted((a, b)))

        parallel_edges[pair].append(
            (key, data)
        )

    seen = set()

    for (a, b), records in (
        parallel_edges.items()
    ):

        curvatures = (
            np.linspace(
                -0.35,
                0.35,
                len(records)
            )
            if len(records) > 1
            else [0.0]
        )

        for curvature, (key, data) in zip(
            curvatures,
            records
        ):

            group = edge_group(data)

            points = curve_points(
                positions[a],
                positions[b],
                curvature
            )

            hover = (
                f"Edge: {key}<br>"
                f"Type: {group}<br>"
                f"Source: {a}<br>"
                f"Target: {b}"
            )

            if "distance_A" in data:

                hover += (
                    "<br>Original distance: "
                    f"{data['distance_A']:.3f} A"
                )

            if "protein_atom_name" in data:

                hover += (
                    "<br>Protein atom: "
                    f"{data['protein_atom_name']}"
                )

            if "vdw_overlap_A" in data:

                hover += (
                    "<br>Radius overlap: "
                    f"{data['vdw_overlap_A']:.3f} A"
                )

            if data.get(
                "hydrogen_projected", False
            ):

                hover += (
                    "<br>Hydrogen anchor projected "
                    "onto its heavy-atom parent"
                    "<br>Original endpoints: "
                    f"{data['original_source']} / "
                    f"{data['original_target']}"
                )

            figure.add_trace(
                go.Scatter(
                    x=points[:, 0],
                    y=points[:, 1],
                    mode="lines",
                    name=group,
                    legendgroup=group,
                    showlegend=group not in seen,
                    visible=(
                        True
                        if default_visible(data)
                        else "legendonly"
                    ),
                    line={
                        "color": edge_color(data),
                        "width": (
                            2.6
                            if default_visible(data)
                            else 1.2
                        ),
                        "dash": (
                            "solid"
                            if data["layer"]
                            == "covalent"
                            else "dash"
                        )
                    },
                    text=[hover] * len(points),
                    hoverinfo="text"
                )
            )

            seen.add(group)

    metric_lookup = (
        metrics.set_index("node_id")
        .to_dict(orient="index")
    )

    for node_type in (
        "ligand_atom",
        "protein_residue"
    ):

        nodes = [
            node
            for node, data in graph.nodes(
                data=True
            )
            if data["node_type"] == node_type
        ]

        if not nodes:
            continue

        xy = np.asarray([
            positions[node]
            for node in nodes
        ])

        hover = []

        for node in nodes:

            data = graph.nodes[node]

            metric = metric_lookup[node]

            hover.append(
                f"{data['label']}<br>"
                f"Node ID: {node}<br>"
                "Chemical records: "
                f"{metric['chemical_edges']}<br>"
                "Geometric records: "
                f"{metric['geometric_edges']}<br>"
                "Overlap records: "
                f"{metric['steric_edges']}<br>"
                "Betweenness: "
                f"{metric['betweenness_centrality']:.4f}"
            )

        is_residue = (
            node_type == "protein_residue"
        )

        figure.add_trace(
            go.Scatter(
                x=xy[:, 0],
                y=xy[:, 1],
                mode=(
                    "markers+text"
                    if is_residue
                    else "markers"
                ),
                name=(
                    "Protein residues"
                    if is_residue
                    else "Ligand heavy atoms"
                ),
                marker={
                    "size": (
                        25
                        if is_residue
                        else 12
                    ),
                    "symbol": (
                        "square"
                        if is_residue
                        else "circle"
                    ),
                    "color": [
                        RESIDUE_COLOR
                        if is_residue
                        else ELEMENT_COLORS.get(
                            graph.nodes[node].get(
                                "element"
                            ),
                            "#929292"
                        )
                        for node in nodes
                    ],
                    "line": {
                        "color": "white",
                        "width": 1
                    }
                },
                text=[
                    graph.nodes[node]["label"]
                    for node in nodes
                ],
                textposition="top center",
                hovertext=hover,
                hoverinfo="text"
            )
        )

    figure.update_layout(
        title={
            "text": (
                f"MolArch NMA V2 - {stem}"
                "<br><sup>"
                "Candidate network | "
                "Topology and protonation review pending"
                "</sup>"
            )
        },
        template="plotly_white",
        xaxis={
            "visible": False
        },
        yaxis={
            "visible": False,
            "scaleanchor": "x",
            "scaleratio": 1
        },
        legend={
            "groupclick": "togglegroup"
        },
        margin={
            "l": 30,
            "r": 30,
            "t": 90,
            "b": 30
        },
        hovermode="closest",
        dragmode="pan"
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

    require(
        path.stat().st_size > 0,
        "Empty HTML output"
    )


# ============================================================
# STATIC 600 DPI TIFF
# ============================================================

def render_tiff(
    graph,
    positions,
    path,
    stem
):

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    fig.patch.set_facecolor("white")

    ax.set_facecolor("white")

    displayed = Counter()

    visible_edges = defaultdict(list)

    for a, b, key, data in graph.edges(
        keys=True,
        data=True
    ):

        if not default_visible(data):
            continue

        pair = tuple(sorted((a, b)))

        visible_edges[pair].append(
            (key, data)
        )

    for (a, b), records in (
        visible_edges.items()
    ):

        curvatures = (
            np.linspace(
                -0.22,
                0.22,
                len(records)
            )
            if len(records) > 1
            else [0.0]
        )

        for curvature, (key, data) in zip(
            curvatures,
            records
        ):

            color = edge_color(data)

            line = FancyArrowPatch(
                positions[a],
                positions[b],
                arrowstyle="-",
                connectionstyle=(
                    f"arc3,rad={curvature}"
                ),
                color=color,
                linewidth=(
                    1.7
                    if data["layer"]
                    == "covalent"
                    else 1.8
                ),
                linestyle=(
                    "-"
                    if data["layer"]
                    == "covalent"
                    else "--"
                ),
                alpha=0.9,
                zorder=1
            )

            ax.add_patch(line)

            displayed[data["layer"]] += 1

    for node, data in graph.nodes(
        data=True
    ):

        x, y = positions[node]

        if (
            data["node_type"]
            == "protein_residue"
        ):

            ax.scatter(
                x,
                y,
                s=450,
                marker="s",
                color=RESIDUE_COLOR,
                edgecolors="white",
                linewidths=1.2,
                zorder=4
            )

            vector = np.asarray([x, y])

            length = np.linalg.norm(vector)

            direction = (
                vector / length
                if length > 0
                else np.array([0, 1])
            )

            label_position = (
                vector + 0.23 * direction
            )

            ax.text(
                label_position[0],
                label_position[1],
                data["label"],
                fontsize=8,
                fontweight="bold",
                color="#253746",
                ha="center",
                va="center",
                zorder=5
            )

        else:

            element = data["element"]

            ax.scatter(
                x,
                y,
                s=100,
                color=ELEMENT_COLORS.get(
                    element,
                    "#929292"
                ),
                edgecolors="white",
                linewidths=0.8,
                zorder=3
            )

            if element != "C":

                ax.text(
                    x,
                    y,
                    element,
                    fontsize=6,
                    color="white",
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=4
                )

    legend = [
        Line2D(
            [0], [0],
            color=LAYER_COLORS["Covalent"],
            lw=2,
            label="Covalent bond"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#C99A47",
            markeredgecolor="white",
            markersize=8,
            label="Ligand heavy atom"
        ),
        Line2D(
            [0], [0],
            marker="s",
            color="none",
            markerfacecolor=RESIDUE_COLOR,
            markeredgecolor="white",
            markersize=8,
            label="Protein residue"
        ),
        Line2D(
            [0], [0],
            color=LAYER_COLORS["Hydrophobic"],
            linestyle="--",
            lw=2,
            label="Hydrophobic candidate"
        ),
        Line2D(
            [0], [0],
            color=LAYER_COLORS["HBAcceptor"],
            linestyle="--",
            lw=2,
            label="H-bond candidate"
        ),
        Line2D(
            [0], [0],
            color=LAYER_COLORS["StericOverlap"],
            linestyle="--",
            lw=2,
            label="Overlap review"
        )
    ]

    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        fontsize=7,
        frameon=False
    )

    ax.set_title(
        "MolArch | Network Molecular Architecture V2",
        fontsize=12,
        fontweight="bold",
        color="#253746",
        pad=15
    )

    fig.text(
        0.5,
        0.91,
        stem,
        ha="center",
        fontsize=8,
        color="#52697D"
    )

    fig.text(
        0.5,
        0.025,
        "Candidate network - scientific QC pending",
        ha="center",
        fontsize=8,
        color="#A33D4B"
    )

    ax.set_aspect("equal")

    ax.set_xlim(-2.3, 2.3)

    ax.set_ylim(-2.3, 2.3)

    ax.axis("off")

    fig.subplots_adjust(
        left=0.05,
        right=0.95,
        top=0.88,
        bottom=0.17
    )

    temporary_png = path.with_name(
        path.stem + ".tmp.png"
    )

    temporary_tiff = path.with_name(
        path.stem + ".tmp.tiff"
    )

    try:

        fig.savefig(
            temporary_png,
            dpi=DPI,
            facecolor="white"
        )

    finally:

        plt.close(fig)

    try:

        with Image.open(
            temporary_png
        ) as image:

            image.convert("RGB").save(
                temporary_tiff,
                format="TIFF",
                dpi=(DPI, DPI),
                compression="tiff_lzw"
            )

        temporary_tiff.replace(path)

    finally:

        temporary_png.unlink(
            missing_ok=True
        )

    with Image.open(path) as image:

        image.load()

        require(
            image.size == IMAGE_SIZE,
            "TIFF dimensions incorrect"
        )

        resolution = image.info.get(
            "dpi"
        )

        require(
            resolution is not None,
            "Missing TIFF DPI"
        )

        require(
            all(
                abs(float(value) - DPI) < 0.1
                for value in resolution
            ),
            "Incorrect TIFF DPI"
        )

        require(
            image.tag_v2.get(259) == 5,
            "TIFF compression is not LZW"
        )

        return {
            "width_px": image.width,
            "height_px": image.height,
            "dpi": [
                float(value)
                for value in resolution
            ],
            "compression": "LZW",
            "displayed_edge_layers": dict(
                displayed
            )
        }


# ============================================================
# MAIN EXECUTION
# ============================================================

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
        NETWORK_DIR,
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
        / f"{args.only}_nma_v2_report.json"
    )

    write_json(
        report_path,
        {"status": "RUNNING"}
    )

    print("=" * 75)
    print("MOLARCH NMA V2")
    print("=" * 75)

    model, digest = load_model(
        args.only
    )

    stem = model["complex"]

    print("Complex:", stem)

    print(
        "[PASS] Unified source integrity",
        flush=True
    )

    print(
        "[RUNNING] Multilayer network",
        flush=True
    )

    graph = build_graph(model)

    summary = validate_graph(
        graph,
        model
    )

    print(
        "[PASS] Multigraph validation"
    )

    projected, hydrogen_parents = (
        create_heavy_projection(graph)
    )

    projected_layers = Counter(
        data["layer"]
        for _, _, data in projected.edges(
            data=True
        )
    )

    for layer in (
        "geometric",
        "chemical",
        "steric"
    ):

        require(
            projected_layers[layer]
            == summary["edge_layers"][layer],
            f"Projection lost {layer} records"
        )

    require(
        projected_layers["covalent"]
        == model["summary"]["ligand_heavy_bonds"],
        "Projected covalent count mismatch"
    )

    print(
        "[PASS] Heavy-atom projection"
    )

    metrics = calculate_metrics(
        projected
    )

    residues = aggregate_residues(
        graph
    )

    print(
        "[PASS] Network metrics"
    )

    positions = create_layout(
        projected
    )

    print(
        "[PASS] Deterministic network layout"
    )

    outputs = export_network(
        graph,
        projected,
        metrics,
        residues,
        positions,
        stem,
        digest
    )

    print(
        "[PASS] GraphML and JSON round-trip"
    )

    html_path = (
        HTML_DIR
        / f"{stem}_NMA_V2.html"
    )

    print(
        "[RUNNING] Interactive HTML",
        flush=True
    )

    render_html(
        projected,
        positions,
        metrics,
        html_path,
        stem
    )

    outputs["html"] = str(html_path)

    print("[PASS] Interactive HTML")

    tiff_qc = None

    if not args.html_only:

        tiff_path = (
            FIGURE_DIR
            / f"{stem}_NMA_V2.tiff"
        )

        print(
            "[RUNNING] 600 DPI TIFF",
            flush=True
        )

        tiff_qc = render_tiff(
            projected,
            positions,
            tiff_path,
            stem
        )

        outputs["tiff"] = str(tiff_path)

        print("[PASS] 600 DPI TIFF")

    report = {
        "complex": stem,
        "status": (
            "PASS_HTML_CANDIDATE"
            if args.html_only
            else "PASS_NETWORK_CANDIDATE"
        ),
        "source_unified_sha256": digest,
        "publication_ready": False,
        "full_network": summary,
        "visualization_network": {
            "nodes": (
                projected.number_of_nodes()
            ),
            "edges": (
                projected.number_of_edges()
            ),
            "edge_layers": dict(
                projected_layers
            ),
            "hydrogen_parent_mappings": len(
                hydrogen_parents
            ),
            "hydrogen_projected_edges": sum(
                bool(
                    data.get(
                        "hydrogen_projected",
                        False
                    )
                )
                for _, _, data
                in projected.edges(
                    data=True
                )
            )
        },
        "graphml_roundtrip_passed": True,
        "json_roundtrip_passed": True,
        "metrics_definition": (
            "Unweighted simple projection of "
            "covalent, geometric and chemical "
            "edges; steric edges excluded"
        ),
        "layout_seed": LAYOUT_SEED,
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

    print("NMA V2 NETWORK SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print("\n[RESIDUE SUMMARY]")

    print(
        residues.to_string(
            index=False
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
