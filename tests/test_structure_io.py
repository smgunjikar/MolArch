from pathlib import Path

import numpy as np
import pytest

from molarch.io import load_pdb, load_sdf, load_structure


def pdb_atom(record, serial, atom_name, residue, chain, residue_number,
             x, y, z, element, altloc="", occupancy=1.0, insertion=""):
    return (
        f"{record:<6}{serial:5d} {atom_name:4s}{altloc:1s}{residue:>3s} "
        f"{chain:1s}{residue_number:4d}{insertion:1s}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{20.0:6.2f}          "
        f"{element:>2s}{'':>2s}\n"
    )


def test_load_pdb_atoms_and_explicit_conect(tmp_path):
    path = tmp_path / "mini.pdb"
    path.write_text(
        pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C")
        + pdb_atom("ATOM", 2, "N", "ALA", "A", 1, 1.2, 0, 0, "N")
        + "CONECT    1    2\nEND\n",
        encoding="ascii",
    )
    system = load_pdb(path)
    assert system.atom_count == 2
    assert system.bond_count == 1
    assert system.topology.bonds[0].kind == "PDB_CONECT"
    assert system.coordinates[1, 0] == pytest.approx(1.2)
    assert system.metadata["connectivity_status"] == "explicit_conect_only"


def test_pdb_does_not_infer_missing_bonds(tmp_path):
    path = tmp_path / "no_bonds.pdb"
    path.write_text(
        pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C")
        + pdb_atom("ATOM", 2, "N", "ALA", "A", 1, 1.2, 0, 0, "N")
        + "END\n",
        encoding="ascii",
    )
    system = load_pdb(path)
    assert system.atom_count == 2
    assert system.bond_count == 0
    assert system.metadata["connectivity_status"] == "no_conect_records"
    assert "not be treated as an MD-ready" in system.metadata["warnings"][0]


def test_pdb_prefers_blank_then_altloc_a(tmp_path):
    path = tmp_path / "altloc.pdb"
    path.write_text(
        pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C", altloc="A", occupancy=0.4)
        + pdb_atom("ATOM", 2, "CA", "ALA", "A", 1, 1, 0, 0, "C", altloc="B", occupancy=0.6)
        + pdb_atom("ATOM", 3, "N", "ALA", "A", 1, 2, 0, 0, "N")
        + "END\n",
        encoding="ascii",
    )
    system = load_pdb(path)
    assert system.atom_count == 2
    assert system.topology.atoms[0].altloc == "A"
    assert system.coordinates[0, 0] == pytest.approx(0.0)


def test_pdb_water_excluded_by_default(tmp_path):
    path = tmp_path / "water.pdb"
    path.write_text(
        pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C")
        + pdb_atom("HETATM", 2, "O", "HOH", "A", 2, 1, 0, 0, "O")
        + "END\n",
        encoding="ascii",
    )
    assert load_pdb(path).atom_count == 1
    assert load_pdb(path, include_water=True).atom_count == 2


def test_pdb_hetero_can_be_excluded(tmp_path):
    path = tmp_path / "hetero.pdb"
    path.write_text(
        pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C")
        + pdb_atom("HETATM", 2, "C1", "LIG", "A", 2, 1, 0, 0, "C")
        + "END\n",
        encoding="ascii",
    )
    assert load_pdb(path, include_hetero=False).atom_count == 1
    assert load_pdb(path, include_hetero=True).atom_count == 2


def test_pdb_missing_element_rejected(tmp_path):
    path = tmp_path / "missing_element.pdb"
    line = pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C")
    path.write_text(line[:76] + "  \nEND\n", encoding="ascii")
    with pytest.raises(ValueError, match="Missing element symbol"):
        load_pdb(path)


def test_pdb_duplicate_selected_serial_rejected(tmp_path):
    path = tmp_path / "duplicate.pdb"
    path.write_text(
        pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C")
        + pdb_atom("ATOM", 1, "N", "GLY", "A", 2, 1, 0, 0, "N")
        + "END\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="Duplicate selected PDB atom serial"):
        load_pdb(path)


def test_pdb_model_index(tmp_path):
    path = tmp_path / "models.pdb"
    path.write_text(
        "MODEL        1\n"
        + pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 1, 0, 0, "C")
        + "ENDMDL\nMODEL        2\n"
        + pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 2, 0, 0, "C")
        + "ENDMDL\nEND\n",
        encoding="ascii",
    )
    assert load_pdb(path, model_index=0).coordinates[0, 0] == pytest.approx(1.0)
    assert load_pdb(path, model_index=1).coordinates[0, 0] == pytest.approx(2.0)


def test_load_structure_dispatches_pdb(tmp_path):
    path = tmp_path / "dispatch.pdb"
    path.write_text(pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, 0, 0, 0, "C"), encoding="ascii")
    assert load_structure(path).metadata["source_format"] == "PDB"


def test_unsupported_structure_format_rejected(tmp_path):
    path = tmp_path / "structure.xyz"
    path.write_text("", encoding="ascii")
    with pytest.raises(ValueError, match="Unsupported structure format"):
        load_structure(path)


def make_rdkit_sdf(path: Path, *, with_conformer=True, two_records=False):
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    rw = Chem.RWMol()
    c = rw.AddAtom(Chem.Atom("C"))
    o = rw.AddAtom(Chem.Atom("O"))
    rw.AddBond(c, o, Chem.BondType.DOUBLE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    mol.SetProp("_Name", "carbonyl")
    mol.SetProp("dataset", "fixture")
    if with_conformer:
        conf = Chem.Conformer(2)
        conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
        conf.SetAtomPosition(1, Point3D(1.23, 0.0, 0.0))
        mol.AddConformer(conf)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    if two_records:
        mol2 = Chem.Mol(mol)
        mol2.SetProp("_Name", "carbonyl_second")
        writer.write(mol2)
    writer.close()


def test_load_sdf_preserves_bond_order_coordinates_and_properties(tmp_path):
    path = tmp_path / "ligand.sdf"
    make_rdkit_sdf(path)
    system = load_sdf(path)
    assert system.name == "carbonyl"
    assert system.atom_count == 2
    assert system.bond_count == 1
    assert system.topology.bonds[0].order == pytest.approx(2.0)
    assert system.metadata["sd_properties"]["dataset"] == "fixture"
    assert system.coordinates[1, 0] == pytest.approx(1.23)


def test_load_sdf_record_index(tmp_path):
    path = tmp_path / "two.sdf"
    make_rdkit_sdf(path, two_records=True)
    assert load_sdf(path, record_index=1).name == "carbonyl_second"


def test_load_sdf_missing_record_rejected(tmp_path):
    path = tmp_path / "single.sdf"
    make_rdkit_sdf(path)
    with pytest.raises(ValueError, match="record 4"):
        load_sdf(path, record_index=4)


def test_load_sdf_without_conformer_rejected(tmp_path, monkeypatch):
    from rdkit import Chem

    path = tmp_path / "no_conf.sdf"
    path.write_text("fixture", encoding="ascii")
    molecule = Chem.MolFromSmiles("CO")
    monkeypatch.setattr(Chem, "SDMolSupplier", lambda *args, **kwargs: iter([molecule]))
    with pytest.raises(ValueError, match="no 3D/2D coordinate conformer"):
        load_sdf(path)


def test_load_sdf_does_not_add_hydrogens(tmp_path):
    path = tmp_path / "heavy_only.sdf"
    make_rdkit_sdf(path)
    system = load_sdf(path)
    assert all(atom.element != "H" for atom in system.topology.atoms)
    assert system.metadata["hydrogens_removed"] is False


def test_sdf_loader_can_be_dispatched(tmp_path):
    path = tmp_path / "ligand.sdf"
    make_rdkit_sdf(path)
    assert load_structure(path).metadata["source_format"] == "SDF"
