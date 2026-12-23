import numpy as np

from rdkit import Chem
from rdkit.Chem import rdDepictor
from scipy.optimize import linear_sum_assignment

from molarch.network import build_molecular_network


def build_molecular_circuit(root, stem):

    graph, mol, report = build_molecular_network(
        root, stem
    )

    # Copy molecule: never overwrite docked coordinates.
    mol2d = Chem.Mol(mol)

    rdDepictor.Compute2DCoords(
        mol2d,
        canonOrient=True,
        clearConfs=True
    )

    xyz = mol2d.GetConformer().GetPositions()

    xy = xyz[:, :2].copy()

    xy -= xy.mean(axis=0)

    extent = np.linalg.norm(xy, axis=1).max()

    if extent <= 0:
        raise ValueError("Invalid ligand depiction")

    # Normalize ligand drawing coordinates.
    xy = xy / extent * 2.8

    positions = {
        f"L{i}": xy[i].tolist()
        for i in range(len(xy))
    }

    residues = sorted(
        n for n, d in graph.nodes(data=True)
        if d["node_type"] == "protein_residue"
    )

    if not residues:
        raise ValueError("No contacting residues")

    preferred_angles = []

    for residue in residues:

        neighbors = list(graph.neighbors(residue))

        ligand_positions = np.asarray([
            positions[n] for n in neighbors
        ])

        weights = np.asarray([
            graph.edges[residue, n]["contact_count"]
            for n in neighbors
        ], dtype=float)

        anchor = np.average(
            ligand_positions,
            axis=0,
            weights=weights
        )

        preferred_angles.append(
            np.arctan2(anchor[1], anchor[0])
        )

    # Evenly distributed candidate slots.
    n_residues = len(residues)

    radius = max(
        4.5,
        n_residues * 0.35
    )

    angles = np.linspace(
        0,
        2 * np.pi,
        n_residues,
        endpoint=False
    )

    best_cost = np.inf
    best_assignment = None
    best_angles = None

    # Optimize rotation and residue-to-slot assignment.
    for offset in np.linspace(
        0,
        2 * np.pi / n_residues,
        36,
        endpoint=False
    ):

        candidate = angles + offset

        delta = (
            np.asarray(preferred_angles)[:, None]
            - candidate[None, :]
        )

        cost = 1 - np.cos(delta)

        rows, cols = linear_sum_assignment(cost)

        score = cost[rows, cols].sum()

        if score < best_cost:

            best_cost = score
            best_assignment = list(zip(rows, cols))
            best_angles = candidate.copy()

    for row, col in best_assignment:

        theta = best_angles[col]

        positions[residues[row]] = [
            float(radius * np.cos(theta)),
            float(radius * np.sin(theta))
        ]

    nodes = []

    for node, data in graph.nodes(data=True):

        entry = {
            "id": node,
            **data,
            "position_2d": positions[node]
        }

        if data["node_type"] == "ligand_atom":

            atom = mol2d.GetAtomWithIdx(
                data["atom_index"]
            )

            entry["formal_charge"] = (
                atom.GetFormalCharge()
            )

        nodes.append(entry)

    edges = [
        {
            "source": u,
            "target": v,
            **data
        }
        for u, v, data in graph.edges(data=True)
    ]

    primary = {}

    for edge in edges:

        if edge["edge_type"] != "geometric_contact":
            continue

        residue = (
            edge["source"]
            if edge["source"].startswith("R:")
            else edge["target"]
        )

        if (
            residue not in primary
            or edge["minimum_distance"]
            < primary[residue]["minimum_distance"]
        ):
            primary[residue] = edge

    primary_keys = {
        frozenset((e["source"], e["target"]))
        for e in primary.values()
    }

    for edge in edges:

        edge["primary"] = (
            frozenset(
                (edge["source"], edge["target"])
            ) in primary_keys
        )

    if len(positions) != graph.number_of_nodes():
        raise ValueError("Circuit node count mismatch")

    if not np.isfinite(
        np.asarray(list(positions.values()))
    ).all():
        raise ValueError("Invalid circuit coordinates")

    report.update({
        "layout": "optimized_radial",
        "layout_radius": float(radius),
        "layout_cost": float(best_cost),
        "primary_contact_edges": len(primary),
        "spatial_coordinates_preserved": False,
        "chemical_topology_preserved": True
    })

    circuit = {
        "complex": stem,
        "nodes": nodes,
        "edges": edges,
        "statistics": report
    }

    return circuit, mol2d