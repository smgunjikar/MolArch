from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class Atom:
    uid: int
    record: str
    original_serial: int
    name: str
    residue: str
    chain: str
    resid: int
    icode: str
    element: str
    xyz: tuple
    occupancy: float
    bfactor: float

    @property
    def residue_key(self):
        return (
            self.chain,
            self.residue,
            self.resid,
            self.icode
        )

    @property
    def residue_label(self):
        return (
            f"{self.residue} "
            f"{self.chain}:{self.resid}{self.icode}"
        )


def infer_element(name, record, explicit=""):

    if explicit.strip():
        return explicit.strip().capitalize()

    cleaned = re.sub(r"^\d+", "", name.strip())

    if not cleaned:
        raise ValueError("Empty atom name")

    if record == "ATOM":

        # Protein atom naming convention:
        # CA is alpha carbon, not calcium.
        element = cleaned[0].upper()

        if element not in {"C", "N", "O", "S", "H", "P"}:
            raise ValueError(
                f"Unsupported protein atom: {name}"
            )

        return element

    # Specific to beta-sitosterol acetate.
    if re.fullmatch(r"[CO]\d*", cleaned):
        return cleaned[0]

    raise ValueError(
        f"Unsupported ligand atom: {name}"
    )


def parse_complex(path):

    path = Path(path)

    protein = []
    ligand = []

    uid = 0

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    if sum(
        line.startswith("MODEL") for line in lines
    ) > 1:
        raise ValueError("Multiple models are unsupported")

    for line in lines:

        record = line[:6].strip()

        if record not in {"ATOM", "HETATM"}:
            continue

        if line[16:17].strip():
            raise ValueError(
                "Alternate atom locations require review"
            )

        uid += 1

        name = line[12:16].strip()
        residue = line[17:20].strip()
        chain = line[21:22].strip()
        resid = int(line[22:26].strip())
        icode = line[26:27].strip()

        element = infer_element(
            name,
            record,
            line[76:78]
        )

        xyz = tuple(
            float(line[start:end])
            for start, end in [
                (30, 38),
                (38, 46),
                (46, 54)
            ]
        )

        if not np.isfinite(xyz).all():
            raise ValueError("Invalid coordinates")

        if record == "HETATM":

            residue = "LIG"
            chain = "L"
            resid = 1
            icode = ""

        elif not residue or not chain:

            raise ValueError(
                f"Missing protein metadata: {line}"
            )

        atom = Atom(
            uid=uid,
            record=record,
            original_serial=int(line[6:11]),
            name=name,
            residue=residue,
            chain=chain,
            resid=resid,
            icode=icode,
            element=element,
            xyz=xyz,
            occupancy=float(line[54:60].strip() or 1),
            bfactor=float(line[60:66].strip() or 0)
        )

        if record == "ATOM":
            protein.append(atom)
        else:
            ligand.append(atom)

    if not protein:
        raise ValueError("Protein atoms not found")

    if len(ligand) != 33:
        raise ValueError(
            f"Expected 33 ligand atoms, found {len(ligand)}"
        )

    if any(a.chain == "L" for a in protein):
        raise ValueError(
            "Synthetic ligand chain conflicts with protein"
        )

    if len({a.name for a in ligand}) != 33:
        raise ValueError("Duplicate ligand atom names")

    return protein, ligand


def coordinates(atoms):

    return np.asarray(
        [atom.xyz for atom in atoms],
        dtype=np.float64
    )


def heavy_atoms(atoms):

    return [
        atom for atom in atoms
        if atom.element != "H"
    ]


def format_pdb_atom(atom):

    name = atom.name

    if len(name) < 4:
        name = f" {name:<3}"

    x, y, z = atom.xyz

    return (
        f"{atom.record:<6}"
        f"{atom.uid:5d} "
        f"{name:4s} "
        f"{atom.residue:>3s} "
        f"{atom.chain:1s}"
        f"{atom.resid:4d}"
        f"{atom.icode:1s}   "
        f"{x:8.3f}"
        f"{y:8.3f}"
        f"{z:8.3f}"
        f"{atom.occupancy:6.2f}"
        f"{atom.bfactor:6.2f}"
        f"          "
        f"{atom.element:>2s}"
    )


def write_pdb(path, atoms, bonds=None):

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    lines = [
        format_pdb_atom(atom)
        for atom in atoms
    ]

    if bonds:

        for first, second in bonds:

            lines.append(
                f"CONECT{first:5d}{second:5d}"
            )

    lines.append("END")

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="ascii"
    )