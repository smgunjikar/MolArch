
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict

import numpy as np

from rdkit import Chem
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ProteinAtom:

    serial: int
    name: str
    element: str
    residue: str
    chain: str
    residue_number: int
    insertion_code: str
    xyz: tuple

    @property
    def residue_key(self):

        return (
            self.chain,
            self.residue_number,
            self.insertion_code,
            self.residue
        )

    @property
    def label(self):

        return (
            f"{self.residue}"
            f"{self.residue_number}"
            f"{self.insertion_code}."
            f"{self.chain or '_'}"
        )


def resolve_complex(root, identifier):

    root = Path(root)

    proteins = sorted(
        (
            root / "data" / "normalized"
            / "proteins"
        ).glob(
            f"{identifier}*_protein.pdb"
        )
    )

    if len(proteins) != 1:

        raise RuntimeError(
            f"Expected one protein for {identifier}, "
            f"found {len(proteins)}"
        )

    protein = proteins[0]

    stem = protein.stem.removesuffix(
        "_protein"
    )

    ligand = (
        root / "data" / "normalized"
        / "ligands"
        / f"{stem}_ligand.sdf"
    )

    if not ligand.is_file():

        raise FileNotFoundError(ligand)

    return stem, protein, ligand


def load_protein_atoms(path):

    atoms = []

    serials = set()

    identities = set()

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as handle:

        for line in handle:

            if line.startswith("ENDMDL"):
                break

            if not line.startswith("ATOM  "):
                continue

            altloc = line[16:17].strip()

            if altloc not in ("", "A"):
                continue

            element = (
                line[76:78].strip().upper()
            )

            if not element:

                raise ValueError(
                    f"Missing element: {line}"
                )

            if element in ("H", "D"):
                continue

            atom = ProteinAtom(
                serial=int(line[6:11]),
                name=line[12:16].strip(),
                element=element,
                residue=line[17:20].strip(),
                chain=line[21:22].strip(),
                residue_number=int(line[22:26]),
                insertion_code=line[26:27].strip(),
                xyz=(
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54])
                )
            )

            identity = (
                atom.residue_key,
                atom.name
            )

            if identity in identities:

                raise ValueError(
                    f"Duplicate atom identity: {identity}"
                )

            if atom.serial in serials:

                raise ValueError(
                    f"Duplicate atom serial: {atom.serial}"
                )

            identities.add(identity)

            serials.add(atom.serial)

            atoms.append(atom)

    if not atoms:

        raise RuntimeError(
            "No protein heavy atoms loaded"
        )

    if not np.isfinite(
        atom_coordinates(atoms)
    ).all():

        raise ValueError(
            "Non-finite protein coordinates"
        )

    return atoms


def atom_coordinates(atoms):

    return np.asarray(
        [atom.xyz for atom in atoms],
        dtype=np.float64
    ).reshape(-1, 3)


def load_ligand(path):

    supplier = Chem.SDMolSupplier(
        str(path),
        sanitize=True,
        removeHs=False
    )

    molecules = [
        mol for mol in supplier
        if mol is not None
    ]

    if len(molecules) != 1:

        raise RuntimeError(
            "Expected exactly one ligand molecule"
        )

    mol = Chem.RemoveHs(molecules[0])

    if mol.GetNumConformers() != 1:

        raise RuntimeError(
            "Expected one ligand conformer"
        )

    xyz = np.asarray(
        mol.GetConformer().GetPositions(),
        dtype=np.float64
    )

    if not np.isfinite(xyz).all():

        raise ValueError(
            "Non-finite ligand coordinates"
        )

    return mol, xyz


def group_residues(atoms):

    groups = defaultdict(list)

    for atom in atoms:

        groups[atom.residue_key].append(atom)

    return dict(groups)


def select_pocket(
    protein_atoms,
    ligand_xyz,
    cutoff=6.0,
    whole_residues=False
):

    if cutoff <= 0:

        raise ValueError(
            "Pocket cutoff must be positive"
        )

    tree = cKDTree(ligand_xyz)

    distances, _ = tree.query(
        atom_coordinates(protein_atoms),
        k=1
    )

    selected = [
        atom
        for atom, distance in zip(
            protein_atoms,
            distances
        )
        if distance <= cutoff
    ]

    if not selected:

        raise RuntimeError(
            "No protein atoms within pocket cutoff"
        )

    if whole_residues:

        keys = {
            atom.residue_key
            for atom in selected
        }

        selected = [
            atom for atom in protein_atoms
            if atom.residue_key in keys
        ]

    return selected


def get_backbone_segments(
    protein_atoms,
    max_ca_distance=4.5
):

    chains = defaultdict(list)

    for atom in protein_atoms:

        if atom.name == "CA":

            chains[atom.chain].append(atom)

    segments = []

    for chain_atoms in chains.values():

        chain_atoms.sort(
            key=lambda atom: (
                atom.residue_number,
                atom.insertion_code
            )
        )

        current = []

        for atom in chain_atoms:

            if current:

                previous = current[-1]

                distance = np.linalg.norm(
                    np.asarray(atom.xyz)
                    - np.asarray(previous.xyz)
                )

                residue_gap = (
                    atom.residue_number
                    - previous.residue_number
                )

                if (
                    distance > max_ca_distance
                    or residue_gap > 1
                ):

                    if len(current) >= 2:
                        segments.append(current)

                    current = []

            current.append(atom)

        if len(current) >= 2:

            segments.append(current)

    return segments
