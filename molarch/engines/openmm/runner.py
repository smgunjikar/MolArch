"""OpenMM CPU adapter for protein-only, explicit-solvent NVT smoke runs.

Scientific scope:
- Input: complete standard-protein PDB; no ligand/cofactor requiring custom
  parameters.
- Preparation: remove crystallographic waters, add standard hydrogens, add
  explicit TIP3P water and ions.
- Dynamics: CPU-only PME NVT using Amber14 protein parameters.
- Excludes: missing heavy-atom/residue repair, ligand parameterization,
  membranes, metals/cofactors, NPT, enhanced sampling, and production protocol
  validation.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform as py_platform
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import OpenMMConfig


@dataclass(frozen=True)
class OpenMMRunResult:
    run_directory: str
    status: str
    atom_count: int
    residue_count: int
    steps: int
    simulated_time_ps: float
    initial_energy_kj_mol: float
    minimized_energy_kj_mol: float
    final_energy_kj_mol: float
    platform: str
    trajectory_path: str
    energy_log_path: str
    metadata_path: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temp.replace(path)


def openmm_runtime_info() -> dict[str, Any]:
    """Return OpenMM version and platform names without selecting a platform."""
    try:
        import openmm
    except ImportError as exc:
        raise RuntimeError("OpenMM is not installed in the active environment") from exc

    platforms = [
        openmm.Platform.getPlatform(i).getName()
        for i in range(openmm.Platform.getNumPlatforms())
    ]
    return {"version": openmm.__version__, "platforms": platforms}


def run_protein_nvt(
    pdb_path: str | Path,
    output_root: str | Path,
    config: OpenMMConfig | None = None,
) -> OpenMMRunResult:
    """Run a short, explicit-solvent protein-only NVT calculation on CPU.

    A unique output directory is created for every invocation. Existing runs
    are never overwritten. The workflow is a pipeline smoke benchmark, not a
    production sampling protocol.
    """
    try:
        import openmm
        from openmm import app, unit
    except ImportError as exc:
        raise RuntimeError("OpenMM is required for this adapter") from exc

    cfg = config or OpenMMConfig()
    source = Path(pdb_path).expanduser().resolve()
    root = Path(output_root).expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Input PDB does not exist: {source}")
    if source.suffix.lower() not in {".pdb", ".ent"}:
        raise ValueError("v0.1 accepts .pdb or .ent protein files")
    if source.stat().st_size == 0:
        raise ValueError("Input PDB is empty")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    metadata_path = run_dir / "run_metadata.json"
    stage = "initialization"
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "RUNNING",
        "run_id": run_id,
        "engine": "OpenMM",
        "engine_version": openmm.__version__,
        "platform": "CPU",
        "ensemble": "NVT",
        "input": {
            "path": str(source),
            "sha256": _sha256(source),
            "bytes": source.stat().st_size,
        },
        "config": cfg.to_dict(),
        "scientific_scope": (
            "Protein-only explicit-solvent NVT smoke benchmark; "
            "not a validated production sampling protocol."
        ),
    }

    try:
        stage = "load_pdb"
        pdb = app.PDBFile(str(source))
        original_atoms = pdb.topology.getNumAtoms()
        original_residues = sum(1 for _ in pdb.topology.residues())
        if original_atoms == 0:
            raise ValueError("PDB contains no atoms")

        stage = "load_forcefield"
        forcefield = app.ForceField(*cfg.forcefield_files)

        stage = "prepare_topology"
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.deleteWater()
        hydrogen_variants = modeller.addHydrogens(forcefield, pH=cfg.ph)

        stage = "solvate"
        modeller.addSolvent(
            forcefield,
            model=cfg.water_model,
            padding=cfg.padding_nm * unit.nanometer,
            ionicStrength=cfg.ionic_strength_molar * unit.molar,
            neutralize=True,
        )

        topology = modeller.topology
        atom_count = topology.getNumAtoms()
        residue_count = sum(1 for _ in topology.residues())
        if atom_count <= original_atoms:
            raise RuntimeError(
                "Preparation did not add expected solvent/hydrogen atoms; "
                "check the input and force-field configuration."
            )
        if topology.getPeriodicBoxVectors() is None:
            raise RuntimeError("Solvated topology has no periodic box vectors")

        stage = "create_system"
        system = forcefield.createSystem(
            topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=cfg.nonbonded_cutoff_nm * unit.nanometer,
            constraints=app.HBonds,
            rigidWater=True,
        )

        stage = "create_integrator"
        integrator = openmm.LangevinMiddleIntegrator(
            cfg.temperature_K * unit.kelvin,
            cfg.friction_per_ps / unit.picosecond,
            cfg.timestep_ps * unit.picoseconds,
        )
        integrator.setRandomNumberSeed(cfg.random_seed)

        stage = "select_cpu_platform"
        platform = openmm.Platform.getPlatformByName("CPU")
        properties = {"Threads": str(cfg.cpu_threads)}

        stage = "initialize_simulation"
        simulation = app.Simulation(topology, system, integrator, platform, properties)
        simulation.context.setPositions(modeller.positions)

        stage = "initial_energy"
        initial_energy = simulation.context.getState(
            getEnergy=True
        ).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

        stage = "minimization"
        simulation.minimizeEnergy(
            tolerance=(cfg.minimization_tolerance_kj_mol_nm
                       * unit.kilojoule_per_mole / unit.nanometer),
            maxIterations=cfg.minimization_max_iterations,
        )
        minimized_energy = simulation.context.getState(
            getEnergy=True
        ).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

        minimized_path = run_dir / "minimized.pdb"
        minimized_state = simulation.context.getState(getPositions=True)
        with minimized_path.open("w", encoding="utf-8") as handle:
            app.PDBFile.writeFile(
                topology, minimized_state.getPositions(), handle, keepIds=True
            )

        stage = "initialize_velocities"
        simulation.context.setVelocitiesToTemperature(
            cfg.temperature_K * unit.kelvin,
            cfg.random_seed,
        )

        trajectory_path = run_dir / "trajectory.dcd"
        energy_log_path = run_dir / "energy.csv"
        simulation.reporters.append(
            app.DCDReporter(
                str(trajectory_path),
                cfg.report_interval,
                enforcePeriodicBox=True,
            )
        )

        stage = "nvt_integration"
        with energy_log_path.open("w", encoding="utf-8", newline="") as energy_handle:
            simulation.reporters.append(
                app.StateDataReporter(
                    energy_handle,
                    cfg.report_interval,
                    step=True,
                    time=True,
                    potentialEnergy=True,
                    kineticEnergy=True,
                    totalEnergy=True,
                    temperature=True,
                    volume=True,
                    separator=",",
                )
            )
            simulation.step(cfg.steps)

        stage = "final_state"
        final_state = simulation.context.getState(
            getEnergy=True, getPositions=True
        )
        final_energy = final_state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        final_positions = final_state.getPositions(asNumpy=True).value_in_unit(
            unit.angstrom
        )
        if not np.isfinite(final_positions).all() or not math.isfinite(final_energy):
            raise RuntimeError("Non-finite final coordinates or energy detected")

        final_path = run_dir / "final.pdb"
        with final_path.open("w", encoding="utf-8") as handle:
            app.PDBFile.writeFile(
                topology, final_state.getPositions(), handle, keepIds=True
            )

        stage = "serialize_reproducibility_state"
        (run_dir / "system.xml").write_text(
            openmm.XmlSerializer.serialize(system), encoding="utf-8"
        )
        (run_dir / "integrator.xml").write_text(
            openmm.XmlSerializer.serialize(integrator), encoding="utf-8"
        )
        simulation.saveState(str(run_dir / "final_state.xml"))

        output_hashes = {}
        for path in sorted(run_dir.iterdir()):
            if path.is_file() and path.name != metadata_path.name:
                output_hashes[path.name] = {
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }

        box_vectors = topology.getPeriodicBoxVectors()
        metadata.update(
            {
                "status": "PASS_OPENMM_CPU_NVT",
                "preparation": {
                    "original_atom_count": original_atoms,
                    "original_residue_count": original_residues,
                    "prepared_atom_count": atom_count,
                    "prepared_residue_count": residue_count,
                    "hydrogen_variants": [
                        str(x) if x is not None else None for x in hydrogen_variants
                    ],
                    "solvent_model": cfg.water_model,
                    "periodic_box_vectors": str(box_vectors),
                },
                "simulation": {
                    "ensemble": "NVT",
                    "platform": platform.getName(),
                    "platform_properties": properties,
                    "steps": cfg.steps,
                    "timestep_ps": cfg.timestep_ps,
                    "simulated_time_ps": cfg.steps * cfg.timestep_ps,
                    "temperature_K": cfg.temperature_K,
                    "initial_potential_energy_kj_mol": float(initial_energy),
                    "minimized_potential_energy_kj_mol": float(minimized_energy),
                    "final_potential_energy_kj_mol": float(final_energy),
                },
                "outputs": output_hashes,
                "python_version": py_platform.python_version(),
                "system_platform": py_platform.platform(),
            }
        )
        _write_json(metadata_path, metadata)

        return OpenMMRunResult(
            run_directory=str(run_dir),
            status="PASS_OPENMM_CPU_NVT",
            atom_count=atom_count,
            residue_count=residue_count,
            steps=cfg.steps,
            simulated_time_ps=cfg.steps * cfg.timestep_ps,
            initial_energy_kj_mol=float(initial_energy),
            minimized_energy_kj_mol=float(minimized_energy),
            final_energy_kj_mol=float(final_energy),
            platform=platform.getName(),
            trajectory_path=str(trajectory_path),
            energy_log_path=str(energy_log_path),
            metadata_path=str(metadata_path),
        )

    except Exception as exc:
        metadata.update(
            {
                "status": "FAILED",
                "failed_stage": stage,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _write_json(metadata_path, metadata)
        raise RuntimeError(
            f"OpenMM protein NVT workflow failed during '{stage}'. "
            f"Failure metadata: {metadata_path}. Original error: {exc}"
        ) from exc
