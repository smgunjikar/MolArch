
import numpy as np

from scipy.spatial import cKDTree


VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98
}


def calculate_steric_overlaps(
    protein_atoms,
    ligand,
    warning_threshold=0.40,
    large_threshold=0.60
):

    if not (
        0 < warning_threshold
        <= large_threshold
    ):
        raise ValueError(
            "Invalid overlap thresholds"
        )

    ligand_xyz = (
        ligand.GetConformer().GetPositions()
    )

    supported = []

    skipped = []

    for index, atom in enumerate(protein_atoms):

        element = atom.element.upper()

        if element == "H":
            continue

        if element not in VDW_RADII:

            skipped.append({
                "index": index,
                "element": element,
                "residue": atom.label
            })

            continue

        supported.append(index)

    if not supported:
        raise RuntimeError(
            "No supported protein atoms"
        )

    protein_xyz = np.asarray([
        protein_atoms[i].xyz
        for i in supported
    ])

    tree = cKDTree(protein_xyz)

    records = []

    max_radius = max(VDW_RADII.values())

    for atom in ligand.GetAtoms():

        if atom.GetAtomicNum() == 1:
            continue

        ligand_index = atom.GetIdx()

        element = atom.GetSymbol().upper()

        if element not in VDW_RADII:
            raise ValueError(
                f"Unsupported ligand element: "
                f"{element}"
            )

        xyz = ligand_xyz[ligand_index]

        ligand_radius = VDW_RADII[element]

        cutoff = (
            ligand_radius + max_radius
            - warning_threshold
        )

        neighbors = tree.query_ball_point(
            xyz,
            cutoff
        )

        for local_index in neighbors:

            protein_index = supported[
                local_index
            ]

            protein_atom = protein_atoms[
                protein_index
            ]

            protein_element = (
                protein_atom.element.upper()
            )

            distance = float(
                np.linalg.norm(
                    xyz - protein_xyz[local_index]
                )
            )

            overlap = (
                ligand_radius
                + VDW_RADII[protein_element]
                - distance
            )

            if overlap < warning_threshold:
                continue

            records.append({
                "type": "geometric_overlap",
                "ligand_atom_index": ligand_index,
                "ligand_element": element,
                "protein_atom_index": protein_index,
                "protein_atom": protein_atom.name,
                "protein_element": protein_element,
                "protein_serial": protein_atom.serial,
                "residue": protein_atom.label,
                "residue_key": list(
                    protein_atom.residue_key
                ),
                "distance_A": distance,
                "overlap_A": float(overlap),
                "severity": (
                    "large_overlap"
                    if overlap >= large_threshold
                    else "warning"
                ),
                "ligand_xyz": xyz.tolist(),
                "protein_xyz": list(
                    protein_atom.xyz
                )
            })

    records.sort(
        key=lambda row: row["overlap_A"],
        reverse=True
    )

    report = {
        "method": "Heavy-atom VDW overlap",
        "warning_threshold_A": warning_threshold,
        "large_threshold_A": large_threshold,
        "overlap_count": len(records),
        "large_overlap_count": sum(
            row["severity"] == "large_overlap"
            for row in records
        ),
        "maximum_overlap_A": max(
            (
                row["overlap_A"]
                for row in records
            ),
            default=0.0
        ),
        "skipped_protein_atoms": skipped,
        "energetic_validation": False,
        "hydrogen_bond_correction": False
    }

    return records, report
