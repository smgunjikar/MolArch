
from pathlib import Path
from collections import Counter

import numpy as np
import mdtraj as md


DSSP_NAMES = {
    "H": "Alpha helix",
    "G": "3-10 helix",
    "I": "Pi helix",
    "E": "Extended beta strand",
    "B": "Isolated beta bridge",
    "T": "Hydrogen-bonded turn",
    "S": "Bend",
    " ": "Coil",
    "NA": "Unassigned"
}


def read_ca_records(path):

    records = []

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as handle:

        for line in handle:

            if line.startswith("ENDMDL"):
                break

            if not line.startswith("ATOM  "):
                continue

            if line[12:16].strip() != "CA":
                continue

            if line[16:17].strip() not in ("", "A"):
                continue

            key = (
                line[21:22].strip(),
                int(line[22:26]),
                line[26:27].strip(),
                line[17:20].strip()
            )

            xyz = np.asarray([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54])
            ])

            records.append((key, xyz))

    if not records:
        raise RuntimeError("No CA atoms found")

    keys = [key for key, _ in records]

    if len(set(keys)) != len(keys):
        raise RuntimeError("Duplicate CA identities")

    return records


def simplify_assignment(code):

    if code in ("H", "G", "I"):
        return "H"

    if code in ("E", "B"):
        return "E"

    if code == "NA":
        return "NA"

    return "C"


def assign_secondary_structure(protein_path):

    protein_path = Path(protein_path)

    trajectory = md.load_pdb(str(protein_path))

    if trajectory.n_frames != 1:
        raise RuntimeError(
            "Expected one protein structure"
        )

    assignments = md.compute_dssp(
        trajectory,
        simplified=False
    )

    if assignments.shape != (
        1,
        trajectory.topology.n_residues
    ):
        raise RuntimeError(
            "Unexpected DSSP result dimensions"
        )

    raw_codes = assignments[0]

    source_ca = read_ca_records(protein_path)

    source_xyz = np.asarray([
        xyz for _, xyz in source_ca
    ])

    result = {}

    mapping_errors = []

    for residue in trajectory.topology.residues:

        ca_atoms = [
            atom for atom in residue.atoms
            if atom.name == "CA"
        ]

        if not ca_atoms:
            continue

        if len(ca_atoms) != 1:
            raise RuntimeError(
                f"Ambiguous CA: {residue}"
            )

        ca = ca_atoms[0]

        # MDTraj coordinates are in nm.
        # Original PDB coordinates are in angstrom.
        xyz = trajectory.xyz[0, ca.index] * 10.0

        distances = np.linalg.norm(
            source_xyz - xyz,
            axis=1
        )

        matches = np.flatnonzero(
            distances <= 0.01
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"Ambiguous coordinate mapping: "
                f"{residue}"
            )

        index = int(matches[0])

        key = source_ca[index][0]

        if key in result:
            raise RuntimeError(
                f"Duplicate residue mapping: {key}"
            )

        if key[1] != residue.resSeq:
            raise RuntimeError(
                f"Residue number mismatch: {key}"
            )

        code = str(raw_codes[residue.index])

        if code not in DSSP_NAMES:
            raise RuntimeError(
                f"Unknown DSSP code: {code}"
            )

        result[key] = code

        mapping_errors.append(
            float(distances[index])
        )

    if len(result) != len(source_ca):
        raise RuntimeError(
            "Incomplete CA mapping"
        )

    raw_counts = Counter(result.values())

    simplified_counts = Counter(
        simplify_assignment(code)
        for code in result.values()
    )

    report = {
        "method": "MDTraj DSSP",
        "mdtraj_version": md.__version__,
        "protein_path": str(protein_path),
        "mapped_residues": len(result),
        "source_ca_count": len(source_ca),
        "raw_counts": dict(raw_counts),
        "simplified_counts": dict(
            simplified_counts
        ),
        "max_mapping_error_A": max(
            mapping_errors,
            default=0.0
        ),
        "unassigned_residues": int(
            raw_counts.get("NA", 0)
        ),
        "assignments": [
            {
                "chain": key[0],
                "residue_number": key[1],
                "insertion_code": key[2],
                "residue_name": key[3],
                "dssp": code,
                "description": DSSP_NAMES[code],
                "simplified": simplify_assignment(
                    code
                )
            }
            for key, code in result.items()
        ]
    }

    return result, report
