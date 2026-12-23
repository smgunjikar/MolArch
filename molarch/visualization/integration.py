"""
MolArch V3 structural and chemical integration.

Preserves source coordinates and consumes existing
unified interaction records without reclassification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from molarch.visualization.interaction_rendering import (
    choose_records,
    render_interactions,
    record_style,
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_unified_dataset(root, stem):

    path = (
        Path(root)
        / "outputs"
        / "intermediate"
        / "unified_interactions"
        / f"{stem}_unified.json"
    )

    require(
        path.is_file(),
        f"Unified dataset missing: {path}"
    )

    dataset = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    require(
        dataset["status"]
        == "PASS_UNIFIED_ANCHOR_MAPPING",
        "Unified dataset has not passed validation"
    )

    require(
        dataset["complex"] == stem,
        "Complex identity mismatch"
    )

    verified_sources = []

    for key, source in dataset["sources"].items():

        source_path = Path(source["path"])

        require(
            source_path.is_file(),
            f"Missing source: {source_path}"
        )

        actual_hash = sha256_file(source_path)

        require(
            actual_hash.lower()
            == source["sha256"].lower(),
            f"Source hash mismatch: {key}"
        )

        verified_sources.append(key)

        print(f"[PASS] Source hash: {key}")

    return dataset, {
        "dataset": str(path),
        "dataset_sha256": sha256_file(path),
        "verified_sources": verified_sources,
        "verified_source_count": len(
            verified_sources
        ),
    }


def validate_scene_anchors(
    dataset,
    ligand,
    protein_atoms,
    mode="combined",
    tolerance_A=0.002,
):

    records = choose_records(
        dataset,
        mode=mode
    )

    ligand_xyz = np.asarray(
        ligand.GetConformer().GetPositions(),
        dtype=float
    )

    protein_xyz = np.asarray(
        [atom.xyz for atom in protein_atoms],
        dtype=float
    )

    require(
        np.isfinite(ligand_xyz).all(),
        "Invalid ligand coordinates"
    )

    require(
        np.isfinite(protein_xyz).all(),
        "Invalid protein coordinates"
    )

    tree = cKDTree(protein_xyz)

    mappings = []

    for record in records:

        anchor = record.get(
            "ligand_normalized_atom",
            record["ligand"]
        )

        require(
            anchor is not None,
            "Missing normalized ligand anchor"
        )

        ligand_index = int(anchor["index"])

        require(
            0 <= ligand_index < len(ligand_xyz),
            "Invalid ligand atom index"
        )

        expected_ligand = np.asarray(
            record["ligand"]["xyz"],
            dtype=float
        )

        expected_protein = np.asarray(
            record["protein"]["xyz"],
            dtype=float
        )

        ligand_error = float(
            np.linalg.norm(
                ligand_xyz[ligand_index]
                - expected_ligand
            )
        )

        require(
            ligand_error <= tolerance_A,
            "Ligand anchor coordinate mismatch"
        )

        require(
            ligand.GetAtomWithIdx(
                ligand_index
            ).GetSymbol().upper()
            == record["ligand"]["element"].upper(),
            "Ligand anchor element mismatch"
        )

        # Find all possible normalized protein atoms.
        # Reject ambiguous coordinate matches.

        candidates = tree.query_ball_point(
            expected_protein,
            r=tolerance_A
        )

        candidates = [
            int(i)
            for i in candidates
            if protein_atoms[i].element.upper()
            == record["protein"]["element"].upper()
        ]

        require(
            len(candidates) == 1,
            "Missing or ambiguous protein anchor: "
            + record["interaction_id"]
        )

        protein_index = candidates[0]

        protein_atom = protein_atoms[
            protein_index
        ]

        protein_error = float(
            np.linalg.norm(
                protein_xyz[protein_index]
                - expected_protein
            )
        )

        measured = float(
            np.linalg.norm(
                ligand_xyz[ligand_index]
                - protein_xyz[protein_index]
            )
        )

        distance_error = abs(
            measured - float(record["distance_A"])
        )

        require(
            distance_error <= 2 * tolerance_A,
            "Mapped interaction distance mismatch"
        )

        mappings.append({
            "interaction_id": record[
                "interaction_id"
            ],
            "interaction_type": record[
                "interaction_type"
            ],
            "ligand_index": ligand_index,
            "protein_index": protein_index,
            "protein_atom": protein_atom.name,
            "protein_residue": protein_atom.label,
            "residue_key": list(
                protein_atom.residue_key
            ),
            "ligand_error_A": ligand_error,
            "protein_error_A": protein_error,
            "distance_error_A": distance_error,
        })

    report = {
        "status": "PASS_SCENE_ANCHOR_MAPPING",
        "selected_records": len(records),
        "interaction_counts": dict(Counter(
            row["interaction_type"]
            for row in records
        )),
        "maximum_ligand_error_A": max(
            (
                row["ligand_error_A"]
                for row in mappings
            ),
            default=0.0
        ),
        "maximum_protein_error_A": max(
            (
                row["protein_error_A"]
                for row in mappings
            ),
            default=0.0
        ),
        "maximum_distance_error_A": max(
            (
                row["distance_error_A"]
                for row in mappings
            ),
            default=0.0
        ),
        "mappings": mappings,
    }

    return records, mappings, report


def add_integrated_interactions(
    plotter,
    dataset,
    records,
    mode="combined",
    show_labels=False,
):

    report = render_interactions(
        plotter,
        dataset,
        mode=mode,
        show_labels=show_labels,
        show_anchors=False,
    )

    require(
        report["rendered_records"] == len(records),
        "Incomplete interaction rendering"
    )

    return report


def add_integrated_legend(
    plotter,
    records,
    surface_mode,
):

    entries = [
        ["Protein ribbons", "#628DAF"],
        ["Protein carbon", "#8197A8"],
        ["Ligand carbon", "#C89B3C"],
        ["Oxygen", "#D63D45"],
        ["Nitrogen", "#3268BA"],
    ]

    if surface_mode != "atomic":

        entries.append([
            "Pocket envelope",
            "#A4C6DC"
        ])

    interaction_entries = {}

    for record in records:

        style = record_style(record)

        kind = record["interaction_type"]

        if kind == "geometric_overlap":

            label = (
                "Large overlap"
                if record.get("severity")
                == "large_overlap"
                else "Overlap warning"
            )

        elif kind in {
            "HBAcceptor",
            "HBDonor"
        }:

            label = "H-bond candidate"

        elif kind == "Hydrophobic":

            label = "Hydrophobic candidate"

        else:

            label = style["label"]

        interaction_entries[label] = style[
            "color"
        ]

    entries.extend([
        [label, color]
        for label, color
        in interaction_entries.items()
    ])

    actor = plotter.add_legend(
        entries,
        bcolor="white",
        border=False,
        size=(0.30, 0.035 * len(entries)),
        loc="lower right",
        face="rectangle",
        name="integrated_legend"
    )

    return {
        "entries": entries,
        "entry_count": len(entries),
        "position": "lower right",
    }