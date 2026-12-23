
"""
MolArch NMA V4.6
Local protein atomic proximity network.

Protein proximity edges represent geometric
relationships, not verified covalent bonds.
"""

from collections import Counter

import numpy as np

from scipy.spatial import cKDTree


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def build_protein_network(
    graph,
    protein_cutoff=4.0,
    minimum_distance=1.8,
    inter_residue_only=True,
):

    require(
        np.isfinite(protein_cutoff)
        and np.isfinite(minimum_distance)
        and protein_cutoff > minimum_distance > 0,
        "Invalid protein proximity thresholds"
    )

    protein_nodes = sorted([
        node
        for node, data in graph.nodes(data=True)
        if data["node_type"] == "protein_atom"
    ])

    require(
        len(protein_nodes) > 0,
        "No protein nodes available"
    )

    coordinates = np.asarray([
        graph.nodes[node]["position"]
        for node in protein_nodes
    ], dtype=np.float64)

    require(
        np.isfinite(coordinates).all(),
        "Invalid protein coordinates"
    )

    tree = cKDTree(coordinates)

    pairs = sorted(
        tree.query_pairs(
            r=protein_cutoff
        )
    )

    edges = []

    degrees = Counter()

    skipped_short = 0

    skipped_same_residue = 0

    for i, j in pairs:

        u = protein_nodes[i]

        v = protein_nodes[j]

        a = coordinates[i]

        b = coordinates[j]

        distance = float(
            np.linalg.norm(a - b)
        )

        if distance < minimum_distance:

            skipped_short += 1

            continue

        residue_u = graph.nodes[u][
            "residue_key"
        ]

        residue_v = graph.nodes[v][
            "residue_key"
        ]

        if (
            inter_residue_only
            and residue_u == residue_v
        ):

            skipped_same_residue += 1

            continue

        require(
            not graph.has_edge(u, v),
            "Protein proximity edge already exists"
        )

        require(
            distance <= protein_cutoff + 1e-8,
            "Protein contact cutoff violation"
        )

        edges.append({
            "source": u,
            "target": v,
            "distance_A": distance,
            "source_residue": (
                graph.nodes[u]["residue_label"]
            ),
            "target_residue": (
                graph.nodes[v]["residue_label"]
            ),
            "edge_type": "protein_proximity",
            "chemical_assignment": False,
        })

        degrees[u] += 1

        degrees[v] += 1

    maximum_distance_error = 0.0

    seen = set()

    for edge in edges:

        u = edge["source"]

        v = edge["target"]

        key = tuple(sorted((u, v)))

        require(
            u != v,
            "Self-loop detected"
        )

        require(
            key not in seen,
            "Duplicate protein proximity edge"
        )

        seen.add(key)

        a = np.asarray(
            graph.nodes[u]["position"],
            dtype=float
        )

        b = np.asarray(
            graph.nodes[v]["position"],
            dtype=float
        )

        distance = float(
            np.linalg.norm(a - b)
        )

        error = abs(
            distance - edge["distance_A"]
        )

        maximum_distance_error = max(
            maximum_distance_error,
            error
        )

    require(
        maximum_distance_error <= 1e-8,
        "Protein proximity distance mismatch"
    )

    require(
        sum(degrees.values()) == 2 * len(edges),
        "Protein network degree mismatch"
    )

    report = {
        "status": "PASS_PROTEIN_PROXIMITY_NETWORK",

        "protein_cutoff_A": float(
            protein_cutoff
        ),

        "minimum_distance_A": float(
            minimum_distance
        ),

        "inter_residue_only": bool(
            inter_residue_only
        ),

        "protein_nodes": len(
            protein_nodes
        ),

        "protein_proximity_edges": len(
            edges
        ),

        "connected_protein_nodes": len(
            degrees
        ),

        "skipped_short_pairs": (
            skipped_short
        ),

        "skipped_same_residue_pairs": (
            skipped_same_residue
        ),

        "maximum_distance_error_A": (
            maximum_distance_error
        ),

        "maximum_protein_degree": (
            max(degrees.values())
            if degrees else 0
        ),

        "protein_covalent_bonds": False,

        "chemical_assignment": False,

        "coordinate_preservation": True,
    }

    return edges, dict(degrees), report
