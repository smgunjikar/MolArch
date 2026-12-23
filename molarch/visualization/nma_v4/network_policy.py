
"""
MolArch NMA V5.3
Coordinate-preserving protein network policy.

Protein-protein edge classes:
    1. Inter-residue geometric proximity
    2. Probable peptide connectivity
    3. Unresolved short-distance pairs

Same-residue pairs are excluded from this
inter-residue network representation.

No molecular coordinates are modified.
"""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


POLICY_VERSION = "NMA_V5.3_PP_POLICY_1"

PEPTIDE_MIN_A = 1.15
PEPTIDE_MAX_A = 1.55

SHORT_DISTANCE_A = 2.0

DISTANCE_TOLERANCE = 1e-8


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def probable_peptide_bond(a, b, distance):

    if a.chain != b.chain:
        return False

    if not a.chain:
        return False

    if a.residue_key == b.residue_key:
        return False

    if a.insertion_code or b.insertion_code:
        return False

    if (
        a.name.strip().upper() == "C"
        and b.name.strip().upper() == "N"
    ):

        carbon = a
        nitrogen = b

    elif (
        b.name.strip().upper() == "C"
        and a.name.strip().upper() == "N"
    ):

        carbon = b
        nitrogen = a

    else:
        return False

    if carbon.element.upper() != "C":
        return False

    if nitrogen.element.upper() != "N":
        return False

    sequential = (
        nitrogen.residue_number
        == carbon.residue_number + 1
    )

    valid_distance = (
        PEPTIDE_MIN_A
        <= distance
        <= PEPTIDE_MAX_A
    )

    return bool(
        sequential and valid_distance
    )


def classify_protein_pair(a, b, distance):

    require(
        np.isfinite(distance)
        and distance > 0,
        "Invalid protein pair distance",
    )

    if a.residue_key == b.residue_key:

        return "same_residue_excluded"

    if probable_peptide_bond(
        a,
        b,
        distance,
    ):

        return "probable_peptide_connectivity"

    if distance < SHORT_DISTANCE_A:

        return "unresolved_short_distance"

    return "protein_protein_proximity"


def build_protein_network_policy(
    protein_atoms,
    protein_indices,
    cutoff=4.0,
):

    require(
        np.isfinite(cutoff)
        and cutoff > 0,
        "Invalid protein cutoff",
    )

    indices = sorted(
        int(i)
        for i in protein_indices
    )

    require(
        len(indices) == len(set(indices)),
        "Duplicate protein indices",
    )

    require(
        len(indices) > 0,
        "No protein nodes supplied",
    )

    require(
        min(indices) >= 0
        and max(indices) < len(protein_atoms),
        "Protein index outside valid range",
    )

    xyz = np.asarray([
        protein_atoms[i].xyz
        for i in indices
    ], dtype=np.float64)

    original = xyz.copy()

    require(
        xyz.shape == (len(indices), 3),
        "Invalid protein coordinates",
    )

    require(
        np.isfinite(xyz).all(),
        "Non-finite coordinates",
    )

    tree = cKDTree(xyz)

    pairs = sorted(
        tree.query_pairs(r=cutoff)
    )

    layers = {
        "protein_protein_proximity": [],
        "probable_peptide_connectivity": [],
        "unresolved_short_distance": [],
        "same_residue_excluded": [],
    }

    seen = set()

    for local_i, local_j in pairs:

        i = indices[local_i]
        j = indices[local_j]

        require(
            i != j,
            "Protein self-loop detected",
        )

        pair = tuple(sorted((i, j)))

        require(
            pair not in seen,
            "Duplicate protein edge",
        )

        seen.add(pair)

        a = protein_atoms[i]
        b = protein_atoms[j]

        distance = float(
            np.linalg.norm(
                xyz[local_i]
                - xyz[local_j]
            )
        )

        require(
            distance
            <= cutoff + DISTANCE_TOLERANCE,
            "Pair exceeds cutoff",
        )

        edge_type = classify_protein_pair(
            a,
            b,
            distance,
        )

        edge = {
            "source_index": int(i),
            "target_index": int(j),

            "source_serial": int(a.serial),
            "target_serial": int(b.serial),

            "source_residue": a.label,
            "target_residue": b.label,

            "source_atom": a.name,
            "target_atom": b.name,

            "source_xyz": [
                float(v) for v in a.xyz
            ],

            "target_xyz": [
                float(v) for v in b.xyz
            ],

            "distance_A": distance,

            "edge_type": edge_type,

            "covalent_connectivity_verified":
                False,
        }

        layers[edge_type].append(edge)

    counts = {
        key: len(value)
        for key, value in layers.items()
    }

    require(
        sum(counts.values()) == len(pairs),
        "Protein pair accounting mismatch",
    )

    require(
        np.array_equal(original, xyz),
        "Protein coordinates changed",
    )

    edge_errors = []

    for edges in layers.values():

        for edge in edges:

            measured = float(
                np.linalg.norm(
                    np.asarray(
                        edge["source_xyz"]
                    )
                    - np.asarray(
                        edge["target_xyz"]
                    )
                )
            )

            edge_errors.append(
                abs(
                    measured
                    - edge["distance_A"]
                )
            )

    maximum_error = max(
        edge_errors,
        default=0.0,
    )

    require(
        maximum_error
        <= DISTANCE_TOLERANCE,
        "Protein edge distance mismatch",
    )

    report = {
        "status":
            "PASS_NMA_V53_PROTEIN_POLICY",

        "policy_version":
            POLICY_VERSION,

        "protein_nodes":
            len(indices),

        "protein_cutoff_A":
            float(cutoff),

        "all_protein_pairs":
            len(pairs),

        "layer_counts":
            counts,

        "maximum_edge_distance_error_A":
            maximum_error,

        "coordinates_modified":
            False,

        "topology_independently_validated":
            False,

        "publication_ready":
            False,
    }

    return layers, report
