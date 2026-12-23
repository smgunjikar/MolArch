"""Structure input adapters for MolArch."""
from __future__ import annotations

from pathlib import Path

from .pdb import load_pdb
from .sdf import load_sdf


def load_structure(path, **kwargs):
    """Dispatch PDB or SDF/MOL structure input by file extension."""
    suffix = Path(path).suffix.lower()
    if suffix in {".pdb", ".ent"}:
        return load_pdb(path, **kwargs)
    if suffix in {".sdf", ".mol"}:
        return load_sdf(path, **kwargs)
    raise ValueError(f"Unsupported structure format {suffix!r}; supported: PDB, ENT, SDF, MOL")


__all__ = ["load_pdb", "load_sdf", "load_structure"]
