"""Coordinate-preserving residue annotations for MolArch MIC V3."""

from collections import defaultdict

import numpy as np


def build_residue_labels(
    records,
    ligand_xyz,
    offset_A=1.8,
):
    """
    Generate one annotation per interacting residue.

    Returns residue names, protein anchor centroids,
    and offset label positions.

    Molecular coordinates are not modified.
    """

    xyz = np.asarray(ligand_xyz, dtype=float)

    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
    ):
        raise ValueError(
            "ligand_xyz must be a nonempty (N, 3) array"
        )

    if not np.isfinite(xyz).all():
        raise ValueError(
            "Nonfinite ligand coordinates"
        )

    offset = float(offset_A)

    if not np.isfinite(offset) or offset <= 0:
        raise ValueError(
            "offset_A must be finite and positive"
        )

    groups = defaultdict(list)

    for record in records:

        residue = record["protein_residue"]

        if (
            not isinstance(residue, str)
            or not residue.strip()
        ):
            raise ValueError(
                "Invalid protein residue identity"
            )

        point = np.asarray(
            record["protein_xyz"],
            dtype=float,
        )

        if (
            point.shape != (3,)
            or not np.isfinite(point).all()
        ):
            raise ValueError(
                f"Invalid protein anchor: {residue}"
            )

        groups[residue].append(point)

    center = xyz.mean(axis=0)

    labels = []
    anchors = []
    positions = []

    for residue, points in sorted(groups.items()):

        anchor = np.unique(
            np.asarray(points),
            axis=0,
        ).mean(axis=0)

        direction = anchor - center

        norm = np.linalg.norm(direction)

        if norm <= 1e-12:

            direction = np.array(
                [1.0, 0.0, 0.0]
            )

            norm = 1.0

        position = (
            anchor
            + offset * direction / norm
        )

        labels.append(residue)
        anchors.append(anchor)
        positions.append(position)

    return {
        "labels": labels,

        "anchors": np.asarray(
            anchors,
            dtype=float,
        ).reshape(-1, 3),

        "positions": np.asarray(
            positions,
            dtype=float,
        ).reshape(-1, 3),

        "offset_A": offset,
    }