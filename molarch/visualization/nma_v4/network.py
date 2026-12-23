
"""
MolArch NMA V4
Coordinate-preserving atomic contact network.

Geometric proximity and chemical interaction candidates
are represented separately.
"""

from collections import Counter

import networkx as nx
import numpy as np

from scipy.spatial import cKDTree

from molarch.visualization.structure import (
    resolve_complex,
    load_protein_atoms,
    load_ligand,
    atom_coordinates,
)

from molarch.visualization.integration import (
    load_unified_dataset,
    validate_scene_anchors,
    sha256_file,
)


ELEMENT_COLORS = {
    "C": "#D4AC43",
    "N": "#3268BA",
    "O": "#D63D45",
    "S": "#E2C33B",
    "P": "#DB8738",
}

PROTEIN_COLOR = "#829CAF"

CONTACT_COLOR = "#527EB9"


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def build_atomic_network(
    root,
    identifier="1AAP",
    contact_cutoff=4.5,
):

    require(
        np.isfinite(contact_cutoff)
        and contact_cutoff > 0,
        "Invalid contact cutoff"
    )

    # -----------------------------------------------
    # Load original normalized molecular structures
    # -----------------------------------------------

    stem, protein_path, ligand_path = resolve_complex(
        root,
        identifier
    )

    protein_atoms = load_protein_atoms(
        protein_path
    )

    ligand, ligand_xyz = load_ligand(
        ligand_path
    )

    protein_xyz = atom_coordinates(
        protein_atoms
    )

    original_ligand_xyz = ligand_xyz.copy()
    original_protein_xyz = protein_xyz.copy()

    # -----------------------------------------------
    # Verify chemical interaction source files
    # -----------------------------------------------

    dataset, source_report = load_unified_dataset(
        root,
        stem
    )

    records, mappings, anchor_report = (
        validate_scene_anchors(
            dataset,
            ligand,
            protein_atoms,
            mode="combined"
        )
    )

    for key, path in (
        ("normalized_protein", protein_path),
        ("normalized_ligand", ligand_path),
    ):
        require(
            sha256_file(path).lower()
            == dataset["sources"][key]["sha256"].lower(),
            f"Normalized source mismatch: {key}"
        )

    graph = nx.Graph()

    # -----------------------------------------------
    # Ligand atomic nodes
    # -----------------------------------------------

    for atom in ligand.GetAtoms():

        index = atom.GetIdx()
        element = atom.GetSymbol().upper()

        graph.add_node(
            f"L:{index}",
            node_type="ligand_atom",
            atom_index=int(index),
            element=element,
            position=ligand_xyz[index].tolist(),
            color=ELEMENT_COLORS.get(
                element,
                "#999999"
            ),
            radius=0.20,
            contact_count=0,
        )

    # -----------------------------------------------
    # Ligand covalent topology
    # -----------------------------------------------

    for bond in ligand.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        distance = float(
            np.linalg.norm(
                ligand_xyz[i] - ligand_xyz[j]
            )
        )

        graph.add_edge(
            f"L:{i}",
            f"L:{j}",
            edge_type="ligand_covalent",
            bond_order=float(
                bond.GetBondTypeAsDouble()
            ),
            distance_A=distance,
            color="#B38D35",
        )

    # -----------------------------------------------
    # Enumerate actual geometric contacts
    # -----------------------------------------------

    tree = cKDTree(protein_xyz)

    neighbors = tree.query_ball_point(
        ligand_xyz,
        r=contact_cutoff
    )

    contact_pairs = {}

    for i, indices in enumerate(neighbors):

        for j in sorted(indices):

            j = int(j)

            distance = float(
                np.linalg.norm(
                    ligand_xyz[i]
                    - protein_xyz[j]
                )
            )

            if distance <= contact_cutoff:

                contact_pairs[(i, j)] = distance

    require(
        len(contact_pairs) > 0,
        "No geometric contacts found"
    )

    # -----------------------------------------------
    # Map existing chemical candidate records
    # -----------------------------------------------

    record_lookup = {
        record["interaction_id"]: record
        for record in records
    }

    require(
        len(record_lookup) == len(records),
        "Duplicate interaction IDs"
    )

    chemical_pairs = {}

    for mapping in mappings:

        pair = (
            int(mapping["ligand_index"]),
            int(mapping["protein_index"])
        )

        record = record_lookup[
            mapping["interaction_id"]
        ]

        chemical_pairs.setdefault(
            pair,
            []
        ).append({
            "interaction_id": record[
                "interaction_id"
            ],
            "interaction_type": record[
                "interaction_type"
            ],
            "distance_A": float(
                record["distance_A"]
            ),
            "overlap_A": record.get(
                "overlap_A"
            ),
            "DHA_angle_deg": record.get(
                "DHA_angle_deg"
            ),
            "severity": record.get(
                "severity"
            ),
        })

    # Include verified chemical anchors even if
    # they fall outside the geometric cutoff.

    all_pairs = (
        set(contact_pairs)
        | set(chemical_pairs)
    )

    protein_indices = sorted({
        j for _, j in all_pairs
    })

    # -----------------------------------------------
    # Protein nodes at actual atomic coordinates
    # -----------------------------------------------

    for j in protein_indices:

        atom = protein_atoms[j]

        graph.add_node(
            f"P:{j}",
            node_type="protein_atom",
            atom_index=int(j),
            serial=int(atom.serial),
            atom_name=atom.name,
            element=atom.element,
            residue_label=atom.label,
            residue_key=list(
                atom.residue_key
            ),
            position=protein_xyz[j].tolist(),
            color=PROTEIN_COLOR,
            radius=0.24,
            contact_count=0,
        )

    # -----------------------------------------------
    # Intermolecular edges
    # -----------------------------------------------

    for i, j in sorted(all_pairs):

        distance = float(
            np.linalg.norm(
                ligand_xyz[i]
                - protein_xyz[j]
            )
        )

        geometric = (i, j) in contact_pairs

        candidates = chemical_pairs.get(
            (i, j),
            []
        )

        graph.add_edge(
            f"L:{i}",
            f"P:{j}",
            edge_type="intermolecular",
            distance_A=distance,
            geometric_contact=geometric,
            chemical_candidates=candidates,
            chemical_candidate_count=len(
                candidates
            ),
            color=CONTACT_COLOR,
        )

        if geometric:

            graph.nodes[
                f"L:{i}"
            ]["contact_count"] += 1

            graph.nodes[
                f"P:{j}"
            ]["contact_count"] += 1

    # -----------------------------------------------
    # Node size represents contact multiplicity
    # -----------------------------------------------

    for _, data in graph.nodes(data=True):

        count = data["contact_count"]

        if data["node_type"] == "protein_atom":

            data["radius"] = float(
                min(
                    0.48,
                    0.19 + 0.045 * np.sqrt(count)
                )
            )

        else:

            data["radius"] = float(
                min(
                    0.34,
                    0.17 + 0.025 * np.sqrt(count)
                )
            )

    # -----------------------------------------------
    # Coordinate and graph integrity checks
    # -----------------------------------------------

    require(
        np.array_equal(
            ligand_xyz,
            original_ligand_xyz
        ),
        "Ligand coordinates modified"
    )

    require(
        np.array_equal(
            protein_xyz,
            original_protein_xyz
        ),
        "Protein coordinates modified"
    )

    maximum_coordinate_error = 0.0

    for _, data in graph.nodes(data=True):

        index = data["atom_index"]

        if data["node_type"] == "ligand_atom":

            expected = original_ligand_xyz[index]

        else:

            expected = original_protein_xyz[index]

        error = float(
            np.linalg.norm(
                np.asarray(data["position"])
                - expected
            )
        )

        maximum_coordinate_error = max(
            maximum_coordinate_error,
            error
        )

    require(
        maximum_coordinate_error <= 1e-8,
        "Network node coordinate mismatch"
    )

    node_counts = Counter(
        data["node_type"]
        for _, data in graph.nodes(data=True)
    )

    edge_counts = Counter(
        data["edge_type"]
        for _, _, data in graph.edges(data=True)
    )

    represented_geometric = sum(
        bool(data.get("geometric_contact", False))
        for _, _, data in graph.edges(data=True)
    )

    represented_chemical = sum(
        len(data.get("chemical_candidates", []))
        for _, _, data in graph.edges(data=True)
    )

    chemical_counts = Counter(
        candidate["interaction_type"]
        for _, _, data in graph.edges(data=True)
        for candidate in data.get(
            "chemical_candidates",
            []
        )
    )

    require(
        node_counts["ligand_atom"]
        == ligand.GetNumAtoms(),
        "Ligand node count mismatch"
    )

    require(
        edge_counts["ligand_covalent"]
        == ligand.GetNumBonds(),
        "Ligand topology mismatch"
    )

    require(
        represented_geometric
        == len(contact_pairs),
        "Geometric contact conservation failed"
    )

    require(
        represented_chemical == len(records),
        "Chemical record conservation failed"
    )

    require(
        edge_counts["intermolecular"]
        == len(all_pairs),
        "Intermolecular edge count mismatch"
    )

    maximum_distance_error = 0.0

    for u, v, data in graph.edges(data=True):

        p = np.asarray(
            graph.nodes[u]["position"]
        )

        q = np.asarray(
            graph.nodes[v]["position"]
        )

        measured = float(
            np.linalg.norm(p - q)
        )

        error = abs(
            measured - data["distance_A"]
        )

        maximum_distance_error = max(
            maximum_distance_error,
            error
        )

        if data.get("geometric_contact", False):

            require(
                measured <= contact_cutoff + 1e-8,
                "Contact cutoff violation"
            )

    require(
        maximum_distance_error <= 1e-8,
        "Network edge distance mismatch"
    )

    require(
        sum(
            data["contact_count"]
            for _, data in graph.nodes(data=True)
        ) == 2 * len(contact_pairs),
        "Contact multiplicity mismatch"
    )

    # -----------------------------------------------
    # Scientific report
    # -----------------------------------------------

    report = {
        "status": "PASS_NMA_V4_ATOMIC_NETWORK",
        "complex": stem,
        "contact_cutoff_A": float(
            contact_cutoff
        ),
        "ligand_nodes": int(
            node_counts["ligand_atom"]
        ),
        "protein_nodes": int(
            node_counts["protein_atom"]
        ),
        "total_nodes": graph.number_of_nodes(),
        "ligand_covalent_edges": int(
            edge_counts["ligand_covalent"]
        ),
        "intermolecular_edges": int(
            edge_counts["intermolecular"]
        ),
        "geometric_contacts": int(
            represented_geometric
        ),
        "chemical_records": int(
            represented_chemical
        ),
        "chemical_counts": dict(
            chemical_counts
        ),
        "total_edges": graph.number_of_edges(),
        "contacting_residues": len({
            protein_atoms[j].residue_key
            for _, j in contact_pairs
        }),
        "connected_components": (
            nx.number_connected_components(graph)
        ),
        "maximum_coordinate_error_A": (
            maximum_coordinate_error
        ),
        "maximum_edge_distance_error_A": (
            maximum_distance_error
        ),
        "source_validation": source_report,
        "anchor_validation": anchor_report,
        "protein_sha256": sha256_file(
            protein_path
        ),
        "ligand_sha256": sha256_file(
            ligand_path
        ),
        "protein_covalent_edges_included": False,
        "chemical_validation": False,
        "protonation_validated": False,
        "publication_ready": False,
        "visual_acceptance": False,
    }

    return graph, ligand, protein_atoms, report
