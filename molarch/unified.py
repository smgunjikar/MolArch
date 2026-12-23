
"""
MolArch Unified Molecular Interaction Model

Provides a shared molecular data backend for:
    GMA V2
    NMA V2
    MIC V2

Scientific scope:
    - Preserved molecular coordinates
    - Geometric contact reconstruction
    - Verified candidate chemical interactions
    - Steric overlap screening
    - Residue-level aggregation
    - Reproducible molecular data export

This module does not calculate binding energies,
validate physiological protonation, or establish
experimental molecular interactions.
"""

from pathlib import Path
from collections import Counter, defaultdict

import hashlib
import json

import numpy as np

from scipy.spatial import cKDTree

from rdkit import Chem


SCHEMA_VERSION = "1.0.0"

GEOMETRIC_CUTOFF_A = 4.0

POCKET_CUTOFF_A = 6.0

DISTANCE_TOLERANCE_A = 0.002

OVERLAP_THRESHOLD_A = 0.4

LARGE_OVERLAP_THRESHOLD_A = 0.8


INTERACTION_STYLES = {
    "Hydrophobic": {
        "color": "#D6A044",
        "line_style": "dashed",
        "display_name": "Hydrophobic"
    },
    "HBAcceptor": {
        "color": "#38A68A",
        "line_style": "dashed",
        "display_name": "Hydrogen bond"
    },
    "VdWContact": {
        "color": "#7896B5",
        "line_style": "dotted",
        "display_name": "Van der Waals contact"
    },
    "GeometricContact": {
        "color": "#929292",
        "line_style": "solid",
        "display_name": "Geometric proximity"
    },
    "StericOverlap": {
        "color": "#D1495B",
        "line_style": "dashed",
        "display_name": "Potential steric overlap"
    }
}


ELEMENT_COLORS = {
    "C": "#66788A",
    "N": "#497FC5",
    "O": "#D75B5B",
    "H": "#DCE2E8",
    "S": "#D6A044",
    "P": "#E18B42"
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def write_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def load_ligand(path):

    supplier = Chem.SDMolSupplier(
        str(path),
        sanitize=True,
        removeHs=False
    )

    molecules = list(supplier)

    require(
        len(molecules) == 1
        and molecules[0] is not None,
        "Invalid prepared ligand"
    )

    return molecules[0]


def load_protein(path):

    mol = Chem.Mol(
        Path(path).read_bytes()
    )

    require(
        mol is not None,
        "Invalid prepared protein"
    )

    Chem.SanitizeMol(mol)

    return mol


def get_coordinates(mol):

    require(
        mol.GetNumConformers() == 1,
        "Expected one conformer"
    )

    xyz = np.asarray(
        mol.GetConformer().GetPositions(),
        dtype=float
    )

    require(
        xyz.shape == (
            mol.GetNumAtoms(),
            3
        ),
        "Invalid molecular coordinate shape"
    )

    require(
        np.isfinite(xyz).all(),
        "Non-finite coordinates"
    )

    return xyz


def atom_id(component, index):

    prefix = {
        "ligand": "L",
        "protein": "P"
    }[component]

    return f"{prefix}:{index:06d}"


def protein_residue_id(info):

    chain = info.GetChainId().strip()

    number = info.GetResidueNumber()

    insertion = (
        info.GetInsertionCode().strip()
    )

    name = info.GetResidueName().strip()

    return (
        f"{chain}:{name}:{number}:{insertion}"
    )


def atom_records(
    mol,
    component,
    original_count
):

    xyz = get_coordinates(mol)

    periodic_table = Chem.GetPeriodicTable()

    records = []

    for atom in mol.GetAtoms():

        index = atom.GetIdx()

        number = atom.GetAtomicNum()

        require(
            number > 0,
            f"Unsupported atomic number: {number}"
        )

        radius = float(
            periodic_table.GetRvdw(number)
        )

        require(
            np.isfinite(radius) and radius > 0,
            f"Invalid VdW radius: {number}"
        )

        record = {
            "atom_id": atom_id(
                component,
                index
            ),
            "component": component,
            "index": index,
            "element": atom.GetSymbol(),
            "atomic_number": number,
            "formal_charge": (
                atom.GetFormalCharge()
            ),
            "aromatic": atom.GetIsAromatic(),
            "is_hydrogen": number == 1,
            "is_heavy": number > 1,
            "generated_hydrogen": (
                number == 1
                and index >= original_count
            ),
            "coordinates_A": (
                xyz[index].tolist()
            ),
            "vdw_radius_A": radius,
            "color": ELEMENT_COLORS.get(
                atom.GetSymbol(),
                "#929292"
            )
        }

        if component == "protein":

            info = atom.GetPDBResidueInfo()

            require(
                info is not None,
                f"Missing residue metadata: {index}"
            )

            record.update({
                "atom_name": (
                    info.GetName().strip()
                ),
                "pdb_serial": (
                    info.GetSerialNumber()
                ),
                "residue_id": (
                    protein_residue_id(info)
                ),
                "residue_name": (
                    info.GetResidueName().strip()
                ),
                "residue_number": (
                    info.GetResidueNumber()
                ),
                "chain": (
                    info.GetChainId().strip()
                ),
                "insertion_code": (
                    info.GetInsertionCode().strip()
                )
            })

        else:

            record["atom_name"] = (
                f"{atom.GetSymbol()}{index}"
            )

            record["residue_id"] = "LIGAND"

        records.append(record)

    return records


def bond_records(mol, component):

    records = []

    for bond in mol.GetBonds():

        begin = bond.GetBeginAtomIdx()

        end = bond.GetEndAtomIdx()

        records.append({
            "bond_id": (
                f"{component}:B"
                f"{bond.GetIdx():06d}"
            ),
            "component": component,
            "begin_atom_id": atom_id(
                component,
                begin
            ),
            "end_atom_id": atom_id(
                component,
                end
            ),
            "begin_index": begin,
            "end_index": end,
            "bond_type": str(
                bond.GetBondType()
            ),
            "bond_order": float(
                bond.GetBondTypeAsDouble()
            ),
            "aromatic": bond.GetIsAromatic(),
            "heavy_atom_bond": (
                bond.GetBeginAtom().GetAtomicNum() > 1
                and
                bond.GetEndAtom().GetAtomicNum() > 1
            )
        })

    return records


def build_residues(protein_atoms):

    grouped = defaultdict(list)

    for atom in protein_atoms:

        grouped[
            atom["residue_id"]
        ].append(atom)

    records = []

    for residue_id, atoms in sorted(
        grouped.items()
    ):

        heavy = [
            atom
            for atom in atoms
            if atom["is_heavy"]
        ]

        require(
            bool(heavy),
            f"No heavy atoms in {residue_id}"
        )

        centroid = np.mean(
            [
                atom["coordinates_A"]
                for atom in heavy
            ],
            axis=0
        )

        first = atoms[0]

        records.append({
            "residue_id": residue_id,
            "residue_name": first["residue_name"],
            "residue_number": first["residue_number"],
            "chain": first["chain"],
            "insertion_code": first["insertion_code"],
            "atom_count": len(atoms),
            "heavy_atom_count": len(heavy),
            "atom_ids": [
                atom["atom_id"]
                for atom in atoms
            ],
            "heavy_atom_ids": [
                atom["atom_id"]
                for atom in heavy
            ],
            "centroid_A": centroid.tolist()
        })

    return records


def spatial_pairs(
    ligand_atoms,
    protein_atoms,
    cutoff
):

    if not ligand_atoms or not protein_atoms:
        return

    ligand_xyz = np.asarray([
        atom["coordinates_A"]
        for atom in ligand_atoms
    ])

    protein_xyz = np.asarray([
        atom["coordinates_A"]
        for atom in protein_atoms
    ])

    tree = cKDTree(protein_xyz)

    neighbors = tree.query_ball_point(
        ligand_xyz,
        r=cutoff
    )

    for li, indices in enumerate(neighbors):

        for pi in sorted(indices):

            distance = float(
                np.linalg.norm(
                    ligand_xyz[li]
                    - protein_xyz[pi]
                )
            )

            if distance <= cutoff:

                yield (
                    ligand_atoms[li],
                    protein_atoms[pi],
                    distance
                )


def build_geometric_contacts(
    ligand_atoms,
    protein_atoms,
    cutoff=GEOMETRIC_CUTOFF_A
):

    ligand_heavy = [
        atom
        for atom in ligand_atoms
        if atom["is_heavy"]
    ]

    protein_heavy = [
        atom
        for atom in protein_atoms
        if atom["is_heavy"]
    ]

    records = []

    for ligand, protein, distance in spatial_pairs(
        ligand_heavy,
        protein_heavy,
        cutoff
    ):

        records.append({
            "contact_id": (
                f"GEO_{len(records) + 1:06d}"
            ),
            "interaction_type": "GeometricContact",
            "ligand_atom_id": ligand["atom_id"],
            "protein_atom_id": protein["atom_id"],
            "ligand_index": ligand["index"],
            "protein_index": protein["index"],
            "protein_residue_id": protein["residue_id"],
            "distance_A": distance,
            "status": "GEOMETRIC_PROXIMITY"
        })

    return records


def build_pocket(
    ligand_atoms,
    protein_atoms,
    cutoff=POCKET_CUTOFF_A
):

    ligand_heavy = [
        atom
        for atom in ligand_atoms
        if atom["is_heavy"]
    ]

    protein_heavy = [
        atom
        for atom in protein_atoms
        if atom["is_heavy"]
    ]

    nearest = {}

    for ligand, protein, distance in spatial_pairs(
        ligand_heavy,
        protein_heavy,
        cutoff
    ):

        key = protein["atom_id"]

        if key not in nearest:

            nearest[key] = distance

        else:

            nearest[key] = min(
                nearest[key],
                distance
            )

    pocket_atoms = [
        {
            "atom_id": key,
            "nearest_ligand_distance_A": value
        }
        for key, value in sorted(
            nearest.items()
        )
    ]

    protein_lookup = {
        atom["atom_id"]: atom
        for atom in protein_atoms
    }

    residues = sorted({
        protein_lookup[
            atom["atom_id"]
        ]["residue_id"]
        for atom in pocket_atoms
    })

    return {
        "cutoff_A": cutoff,
        "atom_count": len(pocket_atoms),
        "residue_count": len(residues),
        "atoms": pocket_atoms,
        "residue_ids": residues
    }


def overlap_record(
    ligand,
    protein,
    distance
):

    radius_sum = (
        ligand["vdw_radius_A"]
        + protein["vdw_radius_A"]
    )

    overlap = radius_sum - distance

    if overlap >= LARGE_OVERLAP_THRESHOLD_A:

        severity = "LARGE_OVERLAP"

    elif overlap >= OVERLAP_THRESHOLD_A:

        severity = "OVERLAP"

    else:

        severity = "BELOW_SCREENING_THRESHOLD"

    hydrogen_involved = (
        ligand["is_hydrogen"]
        or protein["is_hydrogen"]
    )

    return {
        "distance_A": distance,
        "vdw_radius_sum_A": radius_sum,
        "vdw_overlap_A": overlap,
        "severity": severity,
        "hydrogen_involved": hydrogen_involved,
        "generated_hydrogen_involved": (
            ligand["generated_hydrogen"]
            or protein["generated_hydrogen"]
        ),
        "heavy_heavy_pair": (
            ligand["is_heavy"]
            and protein["is_heavy"]
        )
    }


def screen_steric_overlaps(
    ligand_atoms,
    protein_atoms
):

    max_ligand_radius = max(
        atom["vdw_radius_A"]
        for atom in ligand_atoms
    )

    max_protein_radius = max(
        atom["vdw_radius_A"]
        for atom in protein_atoms
    )

    cutoff = (
        max_ligand_radius
        + max_protein_radius
    )

    records = []

    for ligand, protein, distance in spatial_pairs(
        ligand_atoms,
        protein_atoms,
        cutoff
    ):

        screening = overlap_record(
            ligand,
            protein,
            distance
        )

        if (
            screening["vdw_overlap_A"]
            < OVERLAP_THRESHOLD_A
        ):

            continue

        records.append({
            "overlap_id": (
                f"OVL_{len(records) + 1:06d}"
            ),
            "ligand_atom_id": ligand["atom_id"],
            "protein_atom_id": protein["atom_id"],
            "ligand_element": ligand["element"],
            "protein_element": protein["element"],
            "protein_atom_name": protein["atom_name"],
            "protein_residue_id": protein["residue_id"],
            **screening
        })

    return records


def build_chemical_interactions(
    verified,
    ligand_atoms,
    protein_atoms,
    geometric_contacts
):

    geometric_lookup = {
        (
            record["ligand_atom_id"],
            record["protein_atom_id"]
        ): record["contact_id"]
        for record in geometric_contacts
    }

    records = []

    for source in verified["interactions"]:

        geometry = source["geometry"]

        li = geometry["ligand_anchor_index"]

        pi = geometry["protein_anchor_index"]

        require(
            0 <= li < len(ligand_atoms),
            "Invalid ligand anchor index"
        )

        require(
            0 <= pi < len(protein_atoms),
            "Invalid protein anchor index"
        )

        ligand = ligand_atoms[li]

        protein = protein_atoms[pi]

        ligand_xyz = np.asarray(
            ligand["coordinates_A"]
        )

        protein_xyz = np.asarray(
            protein["coordinates_A"]
        )

        distance = float(
            np.linalg.norm(
                ligand_xyz - protein_xyz
            )
        )

        require(
            abs(
                distance - geometry["distance_A"]
            ) <= DISTANCE_TOLERANCE_A,
            "Chemical anchor distance mismatch"
        )

        pair = (
            ligand["atom_id"],
            protein["atom_id"]
        )

        screening = overlap_record(
            ligand,
            protein,
            distance
        )

        interaction_type = source[
            "interaction_type"
        ]

        # Radius overlap is a preliminary screen.
        # Hydrogen bonds require separate chemical
        # interpretation and are not automatically
        # rejected based on spherical radii.

        if interaction_type == "HBAcceptor":

            interpretation = (
                "HBOND_CANDIDATE"
            )

        elif (
            screening["vdw_overlap_A"]
            >= OVERLAP_THRESHOLD_A
        ):

            interpretation = (
                "REVIEW_POTENTIAL_OVERLAP"
            )

        else:

            interpretation = (
                "CHEMICAL_CONTACT_CANDIDATE"
            )

        record = {
            "interaction_id": (
                source["interaction_id"]
            ),
            "interaction_type": interaction_type,
            "ligand_atom_id": ligand["atom_id"],
            "protein_atom_id": protein["atom_id"],
            "protein_residue_id": protein["residue_id"],
            "protein_residue_label": (
                source["protein_residue"]
            ),
            "ligand_atom_ids": [
                atom_id("ligand", index)
                for index in source["ligand_indices"]
            ],
            "protein_atom_ids": [
                atom_id("protein", index)
                for index in source["protein_indices"]
            ],
            "ligand_anchor_xyz": (
                ligand["coordinates_A"]
            ),
            "protein_anchor_xyz": (
                protein["coordinates_A"]
            ),
            "distance_A": distance,
            "geometry": geometry,
            "geometric_contact_id": (
                geometric_lookup.get(pair)
            ),
            "steric_screening": screening,
            "interpretation": interpretation,
            "mapping_status": (
                "MAPPING_GEOMETRY_VERIFIED"
            ),
            "protonation_validated": False,
            "topology_independently_validated": False,
            "original_metadata": (
                source["original_metadata"]
            )
        }

        if "hydrogen_index" in geometry:

            hydrogen_index = geometry[
                "hydrogen_index"
            ]

            hydrogen = protein_atoms[
                hydrogen_index
            ]

            require(
                hydrogen["is_hydrogen"],
                "Invalid donor hydrogen identity"
            )

            record["hydrogen_atom_id"] = (
                hydrogen["atom_id"]
            )

            record["hydrogen_xyz"] = (
                hydrogen["coordinates_A"]
            )

            record["hydrogen_generated"] = (
                hydrogen["generated_hydrogen"]
            )

        records.append(record)

    return records


def aggregate_residues(
    residues,
    geometric_contacts,
    chemical_interactions,
    overlaps
):

    geometric_groups = defaultdict(list)

    chemical_groups = defaultdict(list)

    overlap_groups = defaultdict(list)

    for record in geometric_contacts:

        geometric_groups[
            record["protein_residue_id"]
        ].append(record)

    for record in chemical_interactions:

        chemical_groups[
            record["protein_residue_id"]
        ].append(record)

    for record in overlaps:

        overlap_groups[
            record["protein_residue_id"]
        ].append(record)

    output = []

    for residue in residues:

        key = residue["residue_id"]

        geo = geometric_groups[key]

        chem = chemical_groups[key]

        steric = overlap_groups[key]

        if not geo and not chem and not steric:
            continue

        output.append({
            **residue,
            "geometric_contact_count": len(geo),
            "chemical_interaction_count": len(chem),
            "interaction_counts": dict(
                Counter(
                    record["interaction_type"]
                    for record in chem
                )
            ),
            "minimum_geometric_distance_A": (
                min(
                    record["distance_A"]
                    for record in geo
                )
                if geo else None
            ),
            "minimum_chemical_distance_A": (
                min(
                    record["distance_A"]
                    for record in chem
                )
                if chem else None
            ),
            "potential_overlap_count": len(steric),
            "large_overlap_count": sum(
                record["severity"]
                == "LARGE_OVERLAP"
                for record in steric
            ),
            "heavy_heavy_overlap_count": sum(
                record["heavy_heavy_pair"]
                for record in steric
            ),
            "chemical_interaction_ids": [
                record["interaction_id"]
                for record in chem
            ],
            "geometric_contact_ids": [
                record["contact_id"]
                for record in geo
            ]
        })

    return sorted(
        output,
        key=lambda record: (
            -record["chemical_interaction_count"],
            -record["geometric_contact_count"],
            record["residue_id"]
        )
    )


def build_unified_model(
    preparation,
    verified,
    ligand,
    protein
):

    require(
        preparation["complex"]
        == verified["complex"],
        "Complex identity mismatch"
    )

    require(
        preparation["classification_status"]
        == "CANDIDATE_READY",
        "Preparation not ready"
    )

    require(
        verified["status"]
        == "PASS_MAPPING_GEOMETRY",
        "Interaction verification not ready"
    )

    ligand_atoms = atom_records(
        ligand,
        "ligand",
        preparation["ligand_validation"][
            "original_atoms"
        ]
    )

    protein_atoms = atom_records(
        protein,
        "protein",
        preparation["protein_validation"][
            "original_atoms"
        ]
    )

    ligand_bonds = bond_records(
        ligand,
        "ligand"
    )

    protein_bonds = bond_records(
        protein,
        "protein"
    )

    residues = build_residues(
        protein_atoms
    )

    geometric = build_geometric_contacts(
        ligand_atoms,
        protein_atoms
    )

    pocket = build_pocket(
        ligand_atoms,
        protein_atoms
    )

    overlaps = screen_steric_overlaps(
        ligand_atoms,
        protein_atoms
    )

    chemical = build_chemical_interactions(
        verified,
        ligand_atoms,
        protein_atoms,
        geometric
    )

    residue_summary = aggregate_residues(
        residues,
        geometric,
        chemical,
        overlaps
    )

    large_overlaps = [
        record
        for record in overlaps
        if record["severity"] == "LARGE_OVERLAP"
    ]

    heavy_overlaps = [
        record
        for record in overlaps
        if record["heavy_heavy_pair"]
    ]

    summary = {
        "ligand_atoms": len(ligand_atoms),
        "ligand_heavy_atoms": sum(
            atom["is_heavy"]
            for atom in ligand_atoms
        ),
        "ligand_bonds": len(ligand_bonds),
        "ligand_heavy_bonds": sum(
            bond["heavy_atom_bond"]
            for bond in ligand_bonds
        ),
        "protein_atoms": len(protein_atoms),
        "protein_heavy_atoms": sum(
            atom["is_heavy"]
            for atom in protein_atoms
        ),
        "protein_bonds": len(protein_bonds),
        "protein_residues": len(residues),
        "geometric_contacts": len(geometric),
        "geometric_contact_residues": len({
            record["protein_residue_id"]
            for record in geometric
        }),
        "chemical_interactions": len(chemical),
        "chemical_interaction_residues": len({
            record["protein_residue_id"]
            for record in chemical
        }),
        "chemical_interaction_counts": dict(
            Counter(
                record["interaction_type"]
                for record in chemical
            )
        ),
        "chemical_geometric_anchor_matches": sum(
            record["geometric_contact_id"] is not None
            for record in chemical
        ),
        "pocket_atoms": pocket["atom_count"],
        "pocket_residues": pocket["residue_count"],
        "potential_overlap_pairs": len(overlaps),
        "large_overlap_pairs": len(large_overlaps),
        "heavy_heavy_overlap_pairs": len(
            heavy_overlaps
        ),
        "generated_hydrogen_overlap_pairs": sum(
            record["generated_hydrogen_involved"]
            for record in overlaps
        ),
        "chemical_records_requiring_overlap_review": sum(
            record["interpretation"]
            == "REVIEW_POTENTIAL_OVERLAP"
            for record in chemical
        )
    }

    model = {
        "schema_version": SCHEMA_VERSION,
        "complex": preparation["complex"],
        "status": "UNIFIED_CANDIDATE_READY",
        "coordinate_units": "angstrom",
        "angle_units": "degree",
        "configuration": {
            "geometric_cutoff_A": (
                GEOMETRIC_CUTOFF_A
            ),
            "pocket_cutoff_A": (
                POCKET_CUTOFF_A
            ),
            "overlap_threshold_A": (
                OVERLAP_THRESHOLD_A
            ),
            "large_overlap_threshold_A": (
                LARGE_OVERLAP_THRESHOLD_A
            ),
            "vdw_radius_source": (
                "RDKit periodic table"
            )
        },
        "scientific_qc": {
            "mapping_geometry_verified": True,
            "protein_topology_validated": False,
            "protonation_validated": False,
            "hydrogen_geometry_optimized": False,
            "steric_screening_completed": True,
            "steric_review_required": bool(
                overlaps
            ),
            "publication_ready": False,
            "limitations": [
                "Protein topology is inferred.",
                "Protonation is not pH-specific.",
                "Added hydrogens are not energy-optimized.",
                "Radius overlap is a screening heuristic.",
                "Hydrogen bonds can involve radius overlap.",
                "Interaction counts are not binding energies.",
                "Experimental binding is not established."
            ]
        },
        "summary": summary,
        "visualization": {
            "interaction_styles": INTERACTION_STYLES,
            "element_colors": ELEMENT_COLORS
        },
        "ligand": {
            "atoms": ligand_atoms,
            "bonds": ligand_bonds
        },
        "protein": {
            "atoms": protein_atoms,
            "bonds": protein_bonds,
            "residues": residues
        },
        "pocket": pocket,
        "geometric_contacts": geometric,
        "chemical_interactions": chemical,
        "steric_overlaps": overlaps,
        "residue_summary": residue_summary
    }

    validate_unified_model(model)

    return model


def validate_unified_model(model):

    ligand = model["ligand"]

    protein = model["protein"]

    all_atoms = (
        ligand["atoms"]
        + protein["atoms"]
    )

    atom_lookup = {
        atom["atom_id"]: atom
        for atom in all_atoms
    }

    require(
        len(atom_lookup) == len(all_atoms),
        "Duplicate atom identifiers"
    )

    residue_ids = {
        residue["residue_id"]
        for residue in protein["residues"]
    }

    require(
        len(residue_ids)
        == len(protein["residues"]),
        "Duplicate residue identifiers"
    )

    for atom in protein["atoms"]:

        require(
            atom["residue_id"] in residue_ids,
            "Invalid protein residue reference"
        )

    for component in (ligand, protein):

        for bond in component["bonds"]:

            require(
                bond["begin_atom_id"] in atom_lookup
                and
                bond["end_atom_id"] in atom_lookup,
                "Invalid bond endpoint"
            )

    geometric_ids = {
        record["contact_id"]
        for record in model["geometric_contacts"]
    }

    require(
        len(geometric_ids)
        == len(model["geometric_contacts"]),
        "Duplicate geometric contact identifiers"
    )

    chemical_ids = {
        record["interaction_id"]
        for record in model["chemical_interactions"]
    }

    require(
        len(chemical_ids)
        == len(model["chemical_interactions"]),
        "Duplicate chemical interaction identifiers"
    )

    for collection in (
        model["geometric_contacts"],
        model["chemical_interactions"],
        model["steric_overlaps"]
    ):

        for record in collection:

            li = record["ligand_atom_id"]

            pi = record["protein_atom_id"]

            require(
                li in atom_lookup
                and pi in atom_lookup,
                "Invalid interaction endpoint"
            )

            require(
                atom_lookup[li]["component"]
                == "ligand"
                and
                atom_lookup[pi]["component"]
                == "protein",
                "Invalid interaction component"
            )

            require(
                record["protein_residue_id"]
                == atom_lookup[pi]["residue_id"],
                "Invalid interaction residue reference"
            )

            xyz1 = np.asarray(
                atom_lookup[li]["coordinates_A"]
            )

            xyz2 = np.asarray(
                atom_lookup[pi]["coordinates_A"]
            )

            measured = float(
                np.linalg.norm(xyz1 - xyz2)
            )

            require(
                abs(
                    measured - record["distance_A"]
                ) <= DISTANCE_TOLERANCE_A,
                "Unified interaction distance mismatch"
            )

    for record in model["chemical_interactions"]:

        reference = record["geometric_contact_id"]

        require(
            reference is None
            or reference in geometric_ids,
            "Invalid geometric cross-reference"
        )

    require(
        sum(
            record["chemical_interaction_count"]
            for record in model["residue_summary"]
        )
        == len(model["chemical_interactions"]),
        "Residue chemical count mismatch"
    )

    require(
        sum(
            record["geometric_contact_count"]
            for record in model["residue_summary"]
        )
        == len(model["geometric_contacts"]),
        "Residue geometric count mismatch"
    )

    return True
