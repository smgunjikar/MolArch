
"""
MolArch NMA V3 network analytics.

Graph metrics are descriptive topology measures.
They are not binding-energy estimates.
"""

from collections import Counter, defaultdict

import networkx as nx


def select_layer(graph, edge_types):

    selected = nx.MultiGraph()

    for u, v, key, data in graph.edges(
        keys=True,
        data=True,
    ):

        if data["edge_type"] not in edge_types:
            continue

        selected.add_node(
            u,
            **dict(graph.nodes[u]),
        )

        selected.add_node(
            v,
            **dict(graph.nodes[v]),
        )

        selected.add_edge(
            u,
            v,
            key=key,
            **dict(data),
        )

    if "covalent" in edge_types:

        for node, data in graph.nodes(data=True):

            if data["node_type"] == "ligand_atom":

                selected.add_node(
                    node,
                    **dict(data),
                )

    return selected


def summarize_graph(graph):

    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()

    simple = nx.Graph(graph)

    components = (
        nx.number_connected_components(graph)
        if node_count
        else 0
    )

    return {
        "nodes": node_count,
        "edges": edge_count,
        "unique_node_pairs": (
            simple.number_of_edges()
        ),
        "parallel_edge_excess": (
            edge_count
            - simple.number_of_edges()
        ),
        "connected_components": components,
        "cycle_rank_multigraph": (
            edge_count
            - node_count
            + components
        ),
        "cycle_rank_simple_graph": (
            simple.number_of_edges()
            - node_count
            + components
        ),
        "self_loops": nx.number_of_selfloops(
            graph
        ),
    }


def node_metrics(graph):

    if graph.number_of_nodes() == 0:
        return []

    simple = nx.Graph(graph)

    degree_centrality = nx.degree_centrality(
        simple
    )

    betweenness = nx.betweenness_centrality(
        simple,
        normalized=True,
        weight=None,
    )

    rows = []

    for node, data in graph.nodes(data=True):

        rows.append({
            "node_id": node,
            "label": data.get("label", node),
            "node_type": data["node_type"],
            "multigraph_degree": int(
                graph.degree(node)
            ),
            "unique_neighbor_degree": int(
                simple.degree(node)
            ),
            "degree_centrality": float(
                degree_centrality[node]
            ),
            "betweenness_centrality": float(
                betweenness[node]
            ),
        })

    return sorted(
        rows,
        key=lambda row: (
            -row["betweenness_centrality"],
            -row["unique_neighbor_degree"],
            row["node_id"],
        ),
    )


def residue_participation(graph):

    residues = defaultdict(
        lambda: {
            "chemical_candidates": 0,
            "geometric_warnings": 0,
            "interaction_ids": [],
            "ligand_indices": set(),
            "interaction_types": Counter(),
        }
    )

    for _, _, _, edge in graph.edges(
        keys=True,
        data=True,
    ):

        if edge["edge_type"] == "covalent":
            continue

        residue = edge["protein_residue"]

        row = residues[residue]

        if edge["edge_type"] == "chemical_candidate":

            row["chemical_candidates"] += 1

        elif edge["edge_type"] == "geometric_warning":

            row["geometric_warnings"] += 1

        row["interaction_ids"].append(
            edge["interaction_id"]
        )

        row["ligand_indices"].add(
            edge["ligand_index"]
        )

        row["interaction_types"][
            edge["interaction_type"]
        ] += 1

    output = []

    for residue, row in sorted(
        residues.items()
    ):

        output.append({
            "residue": residue,
            "chemical_candidates": (
                row["chemical_candidates"]
            ),
            "geometric_warnings": (
                row["geometric_warnings"]
            ),
            "total_selected_records": (
                row["chemical_candidates"]
                + row["geometric_warnings"]
            ),
            "interaction_ids": sorted(
                row["interaction_ids"]
            ),
            "unique_ligand_atoms": sorted(
                row["ligand_indices"]
            ),
            "interaction_types": dict(
                row["interaction_types"]
            ),
        })

    return output


def calculate_network_metrics(graph):

    definitions = {
        "covalent": {
            "covalent",
        },
        "chemical_candidates": {
            "chemical_candidate",
        },
        "geometric_warnings": {
            "geometric_warning",
        },
        "covalent_plus_candidates": {
            "covalent",
            "chemical_candidate",
        },
        "combined": {
            "covalent",
            "chemical_candidate",
            "geometric_warning",
        },
    }

    layers = {}

    for name, edge_types in definitions.items():

        layer = select_layer(
            graph,
            edge_types,
        )

        layers[name] = {
            "summary": summarize_graph(layer),
            "node_metrics": node_metrics(layer),
        }

    counts = Counter(
        data["interaction_type"]
        for _, _, _, data
        in graph.edges(
            keys=True,
            data=True,
        )
    )

    return {
        "resolution": graph.graph["resolution"],
        "summary": summarize_graph(graph),
        "interaction_counts": dict(counts),
        "residue_participation": (
            residue_participation(graph)
        ),
        "layers": layers,
        "interpretation": {
            "centrality_graph": (
                "Unweighted simple projection"
            ),
            "multiplicity": (
                "Selected interaction record count"
            ),
            "distance_weighted": False,
            "chemical_validation": False,
            "binding_energy_inferred": False,
            "biological_importance_inferred": False,
        },
    }
