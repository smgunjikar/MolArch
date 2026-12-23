"""MolArch NMA V6.6 chemistry adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


PASS_STATES = {
    "PASS_LOCAL_CHEMISTRY_CANDIDATE",
    "PARTIAL_LOCAL_CHEMISTRY_CANDIDATE",
}

SUPPORTED_TYPES = {
    "Hydrophobic",
    "HBAcceptor",
    "HBDonor",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()


def unavailable(reason):
    return {
        "chemistry_status": "UNAVAILABLE",
        "coverage": None,
        "records": [],
        "record_count": 0,
        "excluded_residues": [],
        "reason": str(reason),
        "publication_ready": False,
    }


def find_report(root, stem, protein_path, ligand_path):

    directory = (
        Path(root)
        / "outputs/reports/nma651"
    )

    expected_hashes = sorted([
        digest(protein_path),
        digest(ligand_path),
    ])

    candidates = []

    for path in directory.glob(
        "*_local_chemistry.json"
    ):
        try:
            report = json.loads(
                path.read_text(encoding="utf-8")
            )

            if report.get("complex") != stem:
                continue

            hashes = sorted(
                report.get(
                    "input_hashes", {}
                ).values()
            )

            if hashes != expected_hashes:
                continue

            if report.get("cutoff_A") != 6.0:
                continue

            candidates.append((path, report))

        except (OSError, ValueError, TypeError):
            continue

    if not candidates:
        return None, None

    candidates.sort(
        key=lambda item: (
            item[0].stat().st_mtime_ns,
            item[0].name,
        ),
        reverse=True,
    )

    return candidates[0]


def validate_records(
    report,
    ligand,
    ligand_xyz,
    protein_atoms,
    protein_xyz,
    tolerance_A=0.002,
):

    ligand_xyz = np.asarray(
        ligand_xyz, dtype=float
    )

    protein_xyz = np.asarray(
        protein_xyz, dtype=float
    )

    require(
        np.isfinite(ligand_xyz).all(),
        "Invalid ligand coordinates",
    )

    require(
        np.isfinite(protein_xyz).all(),
        "Invalid protein coordinates",
    )

    require(
        len(protein_atoms) == len(protein_xyz),
        "Protein atom-coordinate count mismatch",
    )

    require(
        ligand.GetNumAtoms() == len(ligand_xyz),
        "Ligand atom-coordinate count mismatch",
    )

    ligand_tree = cKDTree(ligand_xyz)
    protein_tree = cKDTree(protein_xyz)

    eligible = set(
        report["eligible_target_residues"]
    )

    records = report["anchor_records"]

    require(
        len(records) == report["record_count"],
        "Chemical record count mismatch",
    )

    verified = []
    seen_ids = set()

    for record in records:

        interaction_id = record["interaction_id"]
        interaction_type = record["interaction_type"]

        require(
            interaction_id not in seen_ids,
            "Duplicate interaction ID",
        )

        seen_ids.add(interaction_id)

        require(
            interaction_type in SUPPORTED_TYPES,
            f"Unsupported interaction: {interaction_type}",
        )

        la = record["ligand"]
        pa = record["protein"]

        lxyz = np.asarray(
            la["xyz_A"], dtype=float
        )

        pxyz = np.asarray(
            pa["xyz_A"], dtype=float
        )

        require(
            lxyz.shape == (3,)
            and pxyz.shape == (3,)
            and np.isfinite(lxyz).all()
            and np.isfinite(pxyz).all(),
            "Invalid interaction anchor",
        )

        ligand_matches = [
            i for i in ligand_tree.query_ball_point(
                lxyz, tolerance_A
            )
            if ligand.GetAtomWithIdx(
                i
            ).GetSymbol().upper()
            == la["element"].upper()
        ]

        protein_matches = [
            j for j in protein_tree.query_ball_point(
                pxyz, tolerance_A
            )
            if (
                protein_atoms[j].element.upper()
                == pa["element"].upper()
                and protein_atoms[j].name.strip()
                == pa["name"].strip()
                and protein_atoms[j].serial
                == pa["serial"]
                and protein_atoms[j].label
                == record["protein_residue"]
            )
        ]

        require(
            len(ligand_matches) == 1,
            f"Ambiguous ligand anchor: {interaction_id}",
        )

        require(
            len(protein_matches) == 1,
            f"Ambiguous protein anchor: {interaction_id}",
        )

        i = ligand_matches[0]
        j = protein_matches[0]

        require(
            protein_atoms[j].label in eligible,
            "Interaction outside eligible targets",
        )

        distance = float(
            np.linalg.norm(
                ligand_xyz[i] - protein_xyz[j]
            )
        )

        declared = float(record["distance_A"])

        require(
            np.isfinite(declared),
            "Invalid declared distance",
        )

        error = abs(distance - declared)

        require(
            error <= 2 * tolerance_A,
            f"Distance mismatch: {interaction_id}",
        )

        angle = None

        if interaction_type in {
            "HBAcceptor", "HBDonor"
        }:

            hydrogen = record["hydrogen"]

            h = np.asarray(
                hydrogen["xyz_A"],
                dtype=float,
            )

            protein_donor = (
                interaction_type == "HBAcceptor"
            )

            expected_component = (
                "protein" if protein_donor
                else "ligand"
            )

            require(
                hydrogen["component"]
                == expected_component,
                "Donor identity mismatch",
            )

            require(
                h.shape == (3,)
                and np.isfinite(h).all(),
                "Invalid hydrogen coordinate",
            )

            donor = (
                protein_xyz[j]
                if protein_donor
                else ligand_xyz[i]
            )

            acceptor = (
                ligand_xyz[i]
                if protein_donor
                else protein_xyz[j]
            )

            v = donor - h
            w = acceptor - h

            denominator = float(
                np.linalg.norm(v)
                * np.linalg.norm(w)
            )

            require(
                denominator > 0,
                "Degenerate hydrogen-bond angle",
            )

            angle = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            np.dot(v, w)
                            / denominator,
                            -1.0,
                            1.0,
                        )
                    )
                )
            )

            declared_angle = float(
                record["DHA_angle_deg"]
            )

            require(
                np.isfinite(declared_angle)
                and abs(
                    angle - declared_angle
                ) <= 0.1,
                "Hydrogen-bond angle mismatch",
            )

        verified.append({
            "interaction_id": interaction_id,
            "interaction_type": interaction_type,
            "protein_residue": (
                protein_atoms[j].label
            ),
            "protein_atom": (
                protein_atoms[j].name
            ),
            "ligand_index": i,
            "protein_index": j,
            "ligand_xyz": (
                ligand_xyz[i].tolist()
            ),
            "protein_xyz": (
                protein_xyz[j].tolist()
            ),
            "distance_A": distance,
            "distance_error_A": error,
            "DHA_angle_deg": angle,
            "hydrogen": record.get("hydrogen"),
            "status": "COMPUTATIONAL_CANDIDATE",
        })

    return verified


def select_display_records(
    records,
    mode="residue",
):

    if mode == "all":
        return list(records)

    require(
        mode == "residue",
        "Unknown display mode",
    )

    groups = {}

    for record in records:

        key = (
            record["protein_residue"],
            record["interaction_type"],
        )

        groups.setdefault(key, []).append(
            record
        )

    selected = []

    for key in sorted(groups):

        group = groups[key]

        representative = min(
            group,
            key=lambda r: (
                r["distance_A"],
                r["interaction_id"],
            ),
        )

        selected.append({
            **representative,
            "represented_records": len(group),
            "represented_ids": [
                r["interaction_id"]
                for r in group
            ],
        })

    return selected


def load_chemistry(
    root,
    stem,
    protein_path,
    ligand_path,
    ligand,
    ligand_xyz,
    protein_atoms,
    protein_xyz,
):

    path, report = find_report(
        root,
        stem,
        protein_path,
        ligand_path,
    )

    if report is None:
        return unavailable(
            "No matching chemistry report"
        )

    if report.get("status") not in PASS_STATES:
        return unavailable(
            report.get("error", report.get("status"))
        )

    require(
        report.get("anchor_validation_status")
        == "PASS_LOCAL_ANCHOR_GEOMETRY",
        "Source anchor validation missing",
    )

    require(
        report.get("source_files_modified") is False,
        "Source integrity validation failed",
    )

    requested = set(
        report["requested_target_residues"]
    )

    eligible = set(
        report["eligible_target_residues"]
    )

    excluded = set(
        report["excluded_target_residues"]
    )

    require(
        requested
        and not eligible.intersection(excluded)
        and eligible.union(excluded) == requested,
        "Invalid target coverage partition",
    )

    coverage = len(eligible) / len(requested)

    require(
        abs(
            coverage
            - float(report["target_coverage_fraction"])
        ) < 1e-9,
        "Coverage mismatch",
    )

    records = validate_records(
        report,
        ligand,
        ligand_xyz,
        protein_atoms,
        protein_xyz,
    )

    return {
        "chemistry_status": (
            "PARTIAL_LOCAL"
            if excluded
            else "ALL_LOCAL_TARGETS"
        ),
        "source_report": str(path),
        "source_sha256": digest(path),
        "coverage": coverage,
        "cutoff_A": 6.0,
        "evaluated_types": sorted(
            SUPPORTED_TYPES
        ),
        "requested_residues": sorted(requested),
        "eligible_residues": sorted(eligible),
        "excluded_residues": sorted(excluded),
        "record_count": len(records),
        "interaction_counts": dict(
            Counter(
                r["interaction_type"]
                for r in records
            )
        ),
        "records": records,
        "anchor_validation": "PASS",
        "protonation_validated": False,
        "topology_independently_validated": False,
        "publication_ready": False,
    }