import numpy as np
import networkx as nx

from scipy.spatial.distance import cdist

from molarch.structure import coordinates

from molarch.geometry import (
    RESIDUE_COLORS,
    ELEMENT_COLORS,
    load_molecular_data
)


def distance_color(distance):

    # Geometric distance categories, not bond types.
    if distance < 3.0:
        return "#C44E52"

    if distance < 3.5:
        return "#DD9847"

    if distance < 4.0:
        return "#398C91"

    return "#91A3B0"


def build_molecular_network(root, stem):

    protein, ligand, mol, contacts = (
        load_molecular_data(root, stem)
    )

    xyz = mol.GetConformer().GetPositions()

    graph = nx.Graph()

    # -------------------------------------------------
    # Ligand atom nodes
    # -------------------------------------------------

    for atom in mol.GetAtoms():

        i = atom.GetIdx()
        element = atom.GetSymbol()

        graph.add_node(
            f"L{i}",
            node_type="ligand_atom",
            atom_index=int(i),
            element=element,
            position=xyz[i].tolist(),
            color=ELEMENT_COLORS.get(
                element,
                "#999999"
            ),
            radius=0.19 if element == "C" else 0.23
        )

    # -------------------------------------------------
    # Ligand covalent bonds
    # -------------------------------------------------

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        graph.add_edge(
            f"L{i}",
            f"L{j}",
            edge_type="covalent",
            bond_order=float(
                bond.GetBondTypeAsDouble()
            )
        )

    # -------------------------------------------------
    # Validate and map contact coordinates
    # -------------------------------------------------

    required = {
        "residue_label",
        "distance_angstrom",
        "ligand_x",
        "ligand_y",
        "ligand_z",
        "protein_x",
        "protein_y",
        "protein_z"
    }

    missing = required - set(contacts.columns)

    if missing:
        raise ValueError(
            f"Missing contact columns: {sorted(missing)}"
        )

    contacts = contacts.copy()

    ligand_contact_xyz = contacts[
        ["ligand_x", "ligand_y", "ligand_z"]
    ].to_numpy(dtype=float)

    mapping_distances = cdist(
        ligand_contact_xyz,
        xyz
    )

    nearest = mapping_distances.argmin(axis=1)

    error = float(
        mapping_distances.min(axis=1).max()
    )

    if error > 0.001:
        raise ValueError(
            f"Contact mapping error: {error}"
        )

    contacts["mapped_ligand_index"] = nearest

    protein_contact_xyz = contacts[
        ["protein_x", "protein_y", "protein_z"]
    ].to_numpy(dtype=float)

    calculated = np.linalg.norm(
        ligand_contact_xyz - protein_contact_xyz,
        axis=1
    )

    if not np.allclose(
        calculated,
        contacts["distance_angstrom"].to_numpy(
            dtype=float
        ),
        atol=0.002,
        rtol=0
    ):
        raise ValueError(
            "Contact distance verification failed"
        )

    # -------------------------------------------------
    # Protein residue nodes
    # -------------------------------------------------

    for label, group in contacts.groupby(
        "residue_label",
        sort=True
    ):

        atoms = [
            atom for atom in protein
            if atom.residue_label == label
        ]

        if not atoms:
            raise ValueError(
                f"Residue not found: {label}"
            )

        residue_xyz = coordinates(atoms)

        centroid = residue_xyz.mean(axis=0)

        count = int(len(group))

        minimum = float(
            group["distance_angstrom"].min()
        )

        mean = float(
            group["distance_angstrom"].mean()
        )

        residue_name = atoms[0].residue

        # Bounded square-root scaling for readability.
        radius = min(
            0.80,
            0.20 + 0.085 * np.sqrt(count)
        )

        residue_id = f"R:{label}"

        graph.add_node(
            residue_id,
            node_type="protein_residue",
            label=str(label),
            residue=str(residue_name),
            position=centroid.tolist(),
            contact_count=count,
            minimum_distance=minimum,
            mean_distance=mean,
            heavy_atom_count=len(atoms),
            radius=float(radius),
            color=RESIDUE_COLORS.get(
                residue_name,
                "#A6AAB0"
            )
        )

        # Aggregate all protein atom contacts between
        # a specific ligand atom and this residue.

        for atom_index, subgroup in group.groupby(
            "mapped_ligand_index"
        ):

            shortest = subgroup.loc[
                subgroup["distance_angstrom"].idxmin()
            ]

            d = float(
                shortest["distance_angstrom"]
            )

            graph.add_edge(
                f"L{int(atom_index)}",
                residue_id,
                edge_type="geometric_contact",
                contact_count=int(len(subgroup)),
                minimum_distance=d,
                mean_distance=float(
                    subgroup["distance_angstrom"].mean()
                ),
                protein_contact_position=[
                    float(shortest["protein_x"]),
                    float(shortest["protein_y"]),
                    float(shortest["protein_z"])
                ],
                color=distance_color(d)
            )

    # -------------------------------------------------
    # Network integrity checks
    # -------------------------------------------------

    ligand_nodes = [
        n for n, d in graph.nodes(data=True)
        if d["node_type"] == "ligand_atom"
    ]

    residue_nodes = [
        n for n, d in graph.nodes(data=True)
        if d["node_type"] == "protein_residue"
    ]

    contact_edges = [
        (u, v, d)
        for u, v, d in graph.edges(data=True)
        if d["edge_type"] == "geometric_contact"
    ]

    covalent_edges = [
        (u, v, d)
        for u, v, d in graph.edges(data=True)
        if d["edge_type"] == "covalent"
    ]

    represented_contacts = sum(
        d["contact_count"]
        for _, _, d in contact_edges
    )

    if len(ligand_nodes) != mol.GetNumAtoms():
        raise ValueError("Ligand node count mismatch")

    if len(covalent_edges) != mol.GetNumBonds():
        raise ValueError("Covalent bond count mismatch")

    if represented_contacts != len(contacts):
        raise ValueError("Contact conservation failed")

    if len(residue_nodes) != contacts[
        "residue_label"
    ].nunique():
        raise ValueError("Residue node count mismatch")

    if not nx.is_connected(graph):
        raise ValueError("Unexpected disconnected graph")

    report = {
        "ligand_nodes": len(ligand_nodes),
        "residue_nodes": len(residue_nodes),
        "total_nodes": graph.number_of_nodes(),
        "covalent_edges": len(covalent_edges),
        "contact_edges": len(contact_edges),
        "total_edges": graph.number_of_edges(),
        "represented_contacts": represented_contacts,
        "coordinate_mapping_error": error,
        "connected_components": (
            nx.number_connected_components(graph)
        )
    }

    return graph, mol, report