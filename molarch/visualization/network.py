
"""
MolArch NMA V3
Coordinate-preserving molecular multigraph.
"""

import math
from collections import Counter

import networkx as nx
import numpy as np

from molarch.visualization.structure import group_residues
from molarch.visualization.interaction_rendering import record_style


def require(condition, message):

    if not condition:
        raise ValueError(message)


def xyz_list(value):

    xyz = np.asarray(value, dtype=float)

    require(
        xyz.shape == (3,),
        f"Invalid coordinate shape: {xyz.shape}",
    )

    require(
        np.isfinite(xyz).all(),
        "Non-finite molecular coordinate",
    )

    return xyz.tolist()


def distance_A(a, b):

    return float(
        np.linalg.norm(
            np.asarray(a, dtype=float)
            - np.asarray(b, dtype=float)
        )
    )


def ligand_node_id(index):

    return f"L:{int(index)}"


def protein_node_id(atom):

    return f"P:{int(atom.serial)}"


def residue_node_id(key):

    chain, number, insertion, residue = key

    return (
        f"R:{chain}:{number}:"
        f"{insertion}:{residue}"
    )


def residue_label(key):

    chain, number, insertion, residue = key

    return (
        f"{residue}{number}{insertion}."
        f"{chain or '_'}"
    )


def classify_edge(interaction_type):

    if interaction_type == "geometric_overlap":
        return "geometric_warning"

    return "chemical_candidate"


def build_ligand_graph(ligand, ligand_xyz):

    xyz = np.asarray(ligand_xyz, dtype=float)

    require(
        xyz.shape == (ligand.GetNumAtoms(), 3),
        "Ligand coordinate count mismatch",
    )

    require(
        np.isfinite(xyz).all(),
        "Invalid ligand coordinates",
    )

    graph = nx.MultiGraph()

    for atom in ligand.GetAtoms():

        index = atom.GetIdx()

        graph.add_node(
            ligand_node_id(index),
            node_type="ligand_atom",
            atom_index=index,
            element=atom.GetSymbol(),
            formal_charge=atom.GetFormalCharge(),
            aromatic=atom.GetIsAromatic(),
            xyz=xyz_list(xyz[index]),
            label=f"{atom.GetSymbol()}{index}",
        )

    for bond in ligand.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        graph.add_edge(
            ligand_node_id(i),
            ligand_node_id(j),
            key=f"B:{bond.GetIdx()}",
            edge_type="covalent",
            interaction_type="covalent",
            bond_order=float(
                bond.GetBondTypeAsDouble()
            ),
            distance_A=distance_A(
                xyz[i], xyz[j]
            ),
            color="#AC8534",
        )

    require(
        graph.number_of_nodes()
        == ligand.GetNumAtoms(),
        "Ligand node count mismatch",
    )

    require(
        graph.number_of_edges()
        == ligand.GetNumBonds(),
        "Ligand edge count mismatch",
    )

    return graph


def add_protein_atom_node(
    graph,
    atom,
    protein_index,
):

    node = protein_node_id(atom)

    graph.add_node(
        node,
        node_type="protein_atom",
        protein_index=int(protein_index),
        serial=int(atom.serial),
        atom_name=atom.name,
        element=atom.element,
        residue_key=list(atom.residue_key),
        residue_label=residue_label(
            atom.residue_key
        ),
        xyz=xyz_list(atom.xyz),
        label=(
            f"{residue_label(atom.residue_key)}"
            f" {atom.name}"
        ),
    )

    return node


def add_residue_node(
    graph,
    key,
    residue_atoms,
):

    node = residue_node_id(key)

    ca_atoms = [
        atom
        for atom in residue_atoms
        if atom.name.strip() == "CA"
    ]

    if len(ca_atoms) == 1:

        xyz = xyz_list(ca_atoms[0].xyz)

        method = "CA_coordinate"

    elif len(ca_atoms) == 0:

        xyz = xyz_list(
            np.mean(
                [
                    atom.xyz
                    for atom in residue_atoms
                ],
                axis=0,
            )
        )

        method = "heavy_atom_centroid"

    else:

        raise ValueError(
            f"Multiple CA atoms: {key}"
        )

    graph.add_node(
        node,
        node_type="protein_residue",
        residue_key=list(key),
        residue_label=residue_label(key),
        label=residue_label(key),
        xyz=xyz,
        representative_method=method,
        heavy_atom_count=len(residue_atoms),
    )

    return node


def annotate_multiplicity(graph):

    for node, data in graph.nodes(data=True):

        counts = Counter()

        for _, _, _, edge in graph.edges(
            node,
            keys=True,
            data=True,
        ):

            counts[edge["edge_type"]] += 1

        chemical = counts["chemical_candidate"]
        warnings = counts["geometric_warning"]

        data["covalent_degree"] = counts["covalent"]

        data["chemical_multiplicity"] = chemical

        data["warning_multiplicity"] = warnings

        data["contact_multiplicity"] = (
            chemical + warnings
        )

        data["unique_neighbor_degree"] = len(
            list(graph.neighbors(node))
        )

        if data["node_type"] == "ligand_atom":

            data["display_radius"] = (
                0.24
                if data["element"] == "O"
                else 0.20
            )

        else:

            data["display_radius"] = min(
                0.85,
                0.28 + 0.12 * math.sqrt(
                    chemical + warnings
                ),
            )


def build_molecular_network(
    ligand,
    ligand_xyz,
    protein_atoms,
    records,
    mappings,
    resolution="atomic",
    tolerance_A=0.002,
):

    require(
        resolution in ("atomic", "residue"),
        f"Unknown resolution: {resolution}",
    )

    require(
        len(records) == len(mappings),
        "Record and mapping count mismatch",
    )

    graph = build_ligand_graph(
        ligand,
        ligand_xyz,
    )

    graph.graph.update(
        architecture="MolArch NMA V3",
        resolution=resolution,
        coordinate_units="angstrom",
        chemical_validation=False,
        publication_ready=False,
        interaction_scope="selected_records",
    )

    grouped = group_residues(protein_atoms)

    mapping_by_id = {
        item["interaction_id"]: item
        for item in mappings
    }

    require(
        len(mapping_by_id) == len(mappings),
        "Duplicate interaction mapping IDs",
    )

    seen_ids = set()

    for record in records:

        interaction_id = record["interaction_id"]

        require(
            interaction_id not in seen_ids,
            f"Duplicate interaction ID: {interaction_id}",
        )

        seen_ids.add(interaction_id)

        require(
            interaction_id in mapping_by_id,
            f"Missing mapping: {interaction_id}",
        )

        mapping = mapping_by_id[interaction_id]

        interaction_type = mapping[
            "interaction_type"
        ]

        require(
            record["interaction_type"]
            == interaction_type,
            f"Interaction type mismatch: {interaction_id}",
        )

        ligand_index = int(
            mapping["ligand_index"]
        )

        protein_index = int(
            mapping["protein_index"]
        )

        require(
            0 <= ligand_index
            < ligand.GetNumAtoms(),
            "Ligand index out of range",
        )

        require(
            0 <= protein_index
            < len(protein_atoms),
            "Protein index out of range",
        )

        atom = protein_atoms[protein_index]

        require(
            atom.name == mapping["protein_atom"],
            f"Protein atom mismatch: {interaction_id}",
        )

        require(
            tuple(atom.residue_key)
            == tuple(mapping["residue_key"]),
            f"Residue mismatch: {interaction_id}",
        )

        for field in (
            "ligand_error_A",
            "protein_error_A",
            "distance_error_A",
        ):

            error = float(mapping[field])

            require(
                np.isfinite(error)
                and 0 <= error <= tolerance_A,
                f"Mapping error: {interaction_id} {field}",
            )

        ligand_node = ligand_node_id(
            ligand_index
        )

        ligand_anchor = xyz_list(
            ligand_xyz[ligand_index]
        )

        protein_anchor = xyz_list(
            atom.xyz
        )

        if resolution == "atomic":

            protein_node = add_protein_atom_node(
                graph,
                atom,
                protein_index,
            )

        else:

            key = tuple(atom.residue_key)

            protein_node = add_residue_node(
                graph,
                key,
                grouped[key],
            )

        style = record_style(record)

        graph.add_edge(
            ligand_node,
            protein_node,
            key=interaction_id,
            interaction_id=interaction_id,
            interaction_type=interaction_type,
            edge_type=classify_edge(
                interaction_type
            ),
            ligand_index=ligand_index,
            protein_index=protein_index,
            protein_atom=atom.name,
            protein_residue=residue_label(
                atom.residue_key
            ),
            ligand_anchor_xyz=ligand_anchor,
            protein_anchor_xyz=protein_anchor,
            distance_A=distance_A(
                ligand_anchor,
                protein_anchor,
            ),
            display_distance_A=distance_A(
                graph.nodes[ligand_node]["xyz"],
                graph.nodes[protein_node]["xyz"],
            ),
            color=style["color"],
            radius=float(style["radius"]),
            dash=float(style["dash"]),
            gap=float(style["gap"]),
            label=style["label"],
            source_record=record,
            chemical_validation=False,
        )

    require(
        seen_ids == set(mapping_by_id),
        "Unused or missing interaction mappings",
    )

    require(
        graph.number_of_edges()
        == ligand.GetNumBonds() + len(records),
        "Interaction edge loss detected",
    )

    require(
        nx.number_of_selfloops(graph) == 0,
        "Unexpected molecular self-loop",
    )

    annotate_multiplicity(graph)

    return graph


def graph_to_payload(graph):

    return {
        "metadata": dict(graph.graph),
        "nodes": [
            {
                "id": node,
                **data,
            }
            for node, data
            in graph.nodes(data=True)
        ],
        "edges": [
            {
                "source": source,
                "target": target,
                "key": key,
                **data,
            }
            for source, target, key, data
            in graph.edges(
                keys=True,
                data=True,
            )
        ],
    }
