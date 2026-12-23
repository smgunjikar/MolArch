
from pathlib import Path
from collections import Counter

import numpy as np

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def heavy_atom_coordinates(mol):

    xyz = mol.GetConformer().GetPositions()

    indices = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() > 1
    ]

    return xyz[indices]


def coordinate_error(before, after):

    a = heavy_atom_coordinates(before)
    b = heavy_atom_coordinates(after)

    if a.shape != b.shape:
        raise ValueError("Heavy atom count mismatch")

    distances = np.linalg.norm(a - b, axis=1)

    return float(np.max(distances)) if len(a) else 0.0


def load_ligand(path):

    supplier = Chem.SDMolSupplier(
        str(path),
        removeHs=False,
        sanitize=True
    )

    molecules = list(supplier)

    if len(molecules) != 1 or molecules[0] is None:
        raise ValueError(f"Invalid ligand file: {path}")

    mol = molecules[0]

    if mol.GetNumConformers() != 1:
        raise ValueError("Expected one ligand conformer")

    if not np.isfinite(
        mol.GetConformer().GetPositions()
    ).all():
        raise ValueError("Invalid ligand coordinates")

    return mol


def audit_ligand(mol):

    original = Chem.RemoveHs(Chem.Mol(mol))

    observed = Chem.Mol(original)

    Chem.AssignStereochemistryFrom3D(
        observed,
        replaceExistingTags=True
    )

    expected_smiles = Chem.MolToSmiles(
        original,
        isomericSmiles=True
    )

    observed_smiles = Chem.MolToSmiles(
        observed,
        isomericSmiles=True
    )

    hydrogenated = Chem.AddHs(
        original,
        addCoords=True
    )

    displacement = coordinate_error(
        original,
        hydrogenated
    )

    report = {
        "formula": rdMolDescriptors.CalcMolFormula(
            original
        ),
        "heavy_atoms": original.GetNumAtoms(),
        "heavy_bonds": original.GetNumBonds(),
        "expected_stereochemistry": expected_smiles,
        "coordinate_stereochemistry": observed_smiles,
        "coordinate_stereochemistry_match": (
            expected_smiles == observed_smiles
        ),
        "hydrogenated_atoms": (
            hydrogenated.GetNumAtoms()
        ),
        "added_hydrogens": (
            hydrogenated.GetNumAtoms()
            - original.GetNumAtoms()
        ),
        "heavy_atom_displacement_A": displacement,
        "finite_coordinates": bool(
            np.isfinite(
                hydrogenated.GetConformer().GetPositions()
            ).all()
        )
    }

    report["status"] = (
        "PASS"
        if (
            report["coordinate_stereochemistry_match"]
            and displacement <= 1e-6
            and report["finite_coordinates"]
        )
        else "REVIEW"
    )

    return hydrogenated, report


def atom_identity(atom):

    info = atom.GetPDBResidueInfo()

    if info is None:
        return {
            "atom_index": atom.GetIdx(),
            "element": atom.GetSymbol()
        }

    return {
        "atom_index": atom.GetIdx(),
        "serial": info.GetSerialNumber(),
        "atom_name": info.GetName().strip(),
        "residue_name": info.GetResidueName().strip(),
        "residue_number": info.GetResidueNumber(),
        "chain": info.GetChainId().strip(),
        "insertion_code": info.GetInsertionCode().strip(),
        "element": atom.GetSymbol()
    }


def complete_protein_hydrogens(mol):

    print(
        "[CHEMISTRY] Adding missing protein hydrogens...",
        flush=True
    )

    original_count = mol.GetNumAtoms()

    completed = Chem.AddHs(
        mol,
        addCoords=True,
        addResidueInfo=False
    )

    print(
        f"[CHEMISTRY] Added "
        f"{completed.GetNumAtoms() - original_count} "
        f"hydrogens",
        flush=True
    )

    def residue_key(info):

        return (
            info.GetChainId().strip(),
            info.GetResidueNumber(),
            info.GetInsertionCode().strip(),
            info.GetResidueName().strip()
        )

    used_names = {}
    used_serials = set()

    # Collect original residue identities.

    for atom in mol.GetAtoms():

        info = atom.GetPDBResidueInfo()

        if info is None:
            raise ValueError(
                f"Missing metadata on original atom "
                f"{atom.GetIdx()}"
            )

        key = residue_key(info)

        used_names.setdefault(key, set()).add(
            info.GetName().strip()
        )

        serial = info.GetSerialNumber()

        if serial in used_serials:
            raise ValueError(
                f"Duplicate original serial: {serial}"
            )

        used_serials.add(serial)

    next_serial = max(used_serials, default=0) + 1

    counters = {}

    mapped = 0

    print(
        "[CHEMISTRY] Assigning hydrogen residue metadata...",
        flush=True
    )

    for index in range(
        original_count,
        completed.GetNumAtoms()
    ):

        atom = completed.GetAtomWithIdx(index)

        if atom.GetAtomicNum() != 1:
            raise ValueError(
                f"Unexpected new heavy atom: {index}"
            )

        neighbors = list(atom.GetNeighbors())

        if len(neighbors) != 1:
            raise ValueError(
                f"Invalid hydrogen connectivity: {index}"
            )

        parent = neighbors[0]

        if parent.GetAtomicNum() <= 1:
            raise ValueError(
                f"Invalid hydrogen parent: {index}"
            )

        parent_info = parent.GetPDBResidueInfo()

        if parent_info is None:
            raise ValueError(
                f"Missing parent metadata: "
                f"{parent.GetIdx()}"
            )

        key = residue_key(parent_info)

        names = used_names.setdefault(key, set())

        counter = counters.get(key, 1)

        while True:

            name = f"H{counter:03d}"

            counter += 1

            if len(name) > 4:
                raise ValueError(
                    f"Hydrogen name overflow: {key}"
                )

            if name not in names:
                break

        counters[key] = counter

        names.add(name)

        if next_serial > 99999:
            raise ValueError(
                "PDB atom serial limit exceeded"
            )

        info = Chem.AtomPDBResidueInfo()

        info.SetName(name)

        info.SetSerialNumber(next_serial)

        info.SetResidueName(
            parent_info.GetResidueName()
        )

        info.SetResidueNumber(
            parent_info.GetResidueNumber()
        )

        info.SetChainId(
            parent_info.GetChainId()
        )

        info.SetInsertionCode(
            parent_info.GetInsertionCode()
        )

        info.SetAltLoc(
            parent_info.GetAltLoc()
        )

        info.SetOccupancy(
            parent_info.GetOccupancy()
        )

        info.SetTempFactor(
            parent_info.GetTempFactor()
        )

        info.SetIsHeteroAtom(
            parent_info.GetIsHeteroAtom()
        )

        atom.SetMonomerInfo(info)

        next_serial += 1

        mapped += 1

    print(
        f"[PASS] Hydrogen metadata assigned: {mapped}",
        flush=True
    )

    # Validate original atom coordinates and identities.

    original_xyz = mol.GetConformer().GetPositions()

    completed_xyz = (
        completed.GetConformer().GetPositions()
    )

    displacement = np.linalg.norm(
        original_xyz
        - completed_xyz[:original_count],
        axis=1
    )

    max_displacement = float(
        np.max(displacement)
    )

    if max_displacement > 1e-6:
        raise ValueError(
            "Original protein coordinates changed"
        )

    if not np.isfinite(completed_xyz).all():
        raise ValueError(
            "Non-finite hydrogen coordinates"
        )

    for index in range(original_count):

        before = mol.GetAtomWithIdx(index)

        after = completed.GetAtomWithIdx(index)

        if before.GetAtomicNum() != after.GetAtomicNum():
            raise ValueError(
                f"Original atom identity changed: {index}"
            )

        if atom_identity(before) != atom_identity(after):
            raise ValueError(
                f"Original atom metadata changed: {index}"
            )

    serials = []

    for atom in completed.GetAtoms():

        info = atom.GetPDBResidueInfo()

        if info is None:
            raise ValueError(
                f"Missing completed metadata: "
                f"{atom.GetIdx()}"
            )

        serials.append(info.GetSerialNumber())

    if len(serials) != len(set(serials)):
        raise ValueError(
            "Duplicate serial numbers after completion"
        )

    Chem.SanitizeMol(completed)

    print(
        f"[PASS] Completed protein atoms: "
        f"{completed.GetNumAtoms()}",
        flush=True
    )

    print(
        f"[PASS] Original atom displacement: "
        f"{max_displacement:.8f} A",
        flush=True
    )

    print(
        "[PASS] Unique serial numbers",
        flush=True
    )

    print(
        "[PASS] Protein chemical sanitization",
        flush=True
    )

    return completed


def audit_protein(path):

    path = Path(path)

    mol = Chem.MolFromPDBFile(
        str(path),
        sanitize=False,
        removeHs=False,
        proximityBonding=True
    )

    if mol is None:
        raise ValueError(f"Cannot parse protein: {path}")

    if mol.GetNumConformers() != 1:
        raise ValueError("Expected one protein conformer")

    source_records = sum(
        line.startswith(("ATOM  ", "HETATM"))
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    )

    atoms = list(mol.GetAtoms())

    report = {
        "source_atom_records": source_records,
        "parsed_atoms": mol.GetNumAtoms(),
        "parsed_bonds": mol.GetNumBonds(),
        "atom_count_match": (
            source_records == mol.GetNumAtoms()
        ),
        "element_counts": dict(
            Counter(atom.GetSymbol() for atom in atoms)
        ),
        "finite_coordinates": bool(
            np.isfinite(
                mol.GetConformer().GetPositions()
            ).all()
        )
    }

    residues = set()
    missing_metadata = []
    hydrogen_issues = []
    hydrogen_neighbors = Counter()

    for atom in atoms:

        info = atom.GetPDBResidueInfo()

        if info is None:

            missing_metadata.append(
                atom.GetIdx()
            )

        else:

            residues.add((
                info.GetChainId().strip(),
                info.GetResidueNumber(),
                info.GetInsertionCode().strip(),
                info.GetResidueName().strip()
            ))

        if atom.GetAtomicNum() == 1:

            neighbors = list(atom.GetNeighbors())

            if len(neighbors) != 1:

                hydrogen_issues.append({
                    "atom": atom_identity(atom),
                    "degree": len(neighbors)
                })

            else:

                hydrogen_neighbors[
                    neighbors[0].GetSymbol()
                ] += 1

    report["residue_count"] = len(residues)

    report["missing_atom_metadata"] = (
        missing_metadata
    )

    report["hydrogen_connectivity_issues"] = (
        hydrogen_issues
    )

    report["hydrogen_parent_elements"] = dict(
        hydrogen_neighbors
    )

    # Record chemical problems before sanitization.

    mol.UpdatePropertyCache(strict=False)

    problems = Chem.DetectChemistryProblems(mol)

    report["chemistry_problems"] = [
        {
            "type": problem.GetType(),
            "message": problem.Message()
        }
        for problem in problems
    ]

    sanitize_result = Chem.SanitizeMol(
        mol,
        catchErrors=True
    )

    report["sanitize_result"] = str(
        sanitize_result
    )

    sanitized = (
        sanitize_result
        == Chem.SanitizeFlags.SANITIZE_NONE
    )

    report["sanitized"] = sanitized

    if not sanitized:

        report["status"] = "REVIEW"
        report["hydrogen_completion"] = "NOT_ATTEMPTED"

        return None, report

    report["formal_charge"] = Chem.GetFormalCharge(mol)

    report["connected_components"] = len(
        Chem.GetMolFrags(mol)
    )

    report["isolated_heavy_atoms"] = [
        atom_identity(atom)
        for atom in mol.GetAtoms()
        if (
            atom.GetAtomicNum() > 1
            and atom.GetDegree() == 0
        )
    ]

    report["existing_hydrogens"] = sum(
        atom.GetAtomicNum() == 1
        for atom in mol.GetAtoms()
    )

    report["implicit_hydrogens"] = sum(
        atom.GetNumImplicitHs()
        for atom in mol.GetAtoms()
    )

    # Generate a candidate hydrogen-completed structure.
    # This is not a pH-specific protonation procedure.

    completed = complete_protein_hydrogens(mol)

    report["added_hydrogens"] = (
        completed.GetNumAtoms() - mol.GetNumAtoms()
    )

    report["completed_atoms"] = (
        completed.GetNumAtoms()
    )

    report["completed_hydrogens"] = sum(
        atom.GetAtomicNum() == 1
        for atom in completed.GetAtoms()
    )

    report["heavy_atom_displacement_A"] = (
        coordinate_error(mol, completed)
    )

    report["completed_coordinates_finite"] = bool(
        np.isfinite(
            completed.GetConformer().GetPositions()
        ).all()
    )

    report["completed_missing_metadata"] = [
        atom.GetIdx()
        for atom in completed.GetAtoms()
        if atom.GetPDBResidueInfo() is None
    ]

    report["hydrogen_completion"] = (
    "RDKit valence-based hydrogen addition "
    "with explicit parent-residue metadata mapping"
    )

    report["protonation_validated"] = False

    checks = [
        report["atom_count_match"],
        report["finite_coordinates"],
        not report["missing_atom_metadata"],
        not report["hydrogen_connectivity_issues"],
        not report["chemistry_problems"],
        not report["isolated_heavy_atoms"],
        not report["completed_missing_metadata"],
        report["completed_coordinates_finite"],
        report["heavy_atom_displacement_A"] <= 1e-6
    ]

    report["status"] = (
        "PASS_CANDIDATE"
        if all(checks)
        else "REVIEW"
    )

    return completed, report
