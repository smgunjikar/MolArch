# MolArch

**MolArch** is an alpha-stage molecular structure, interaction-network and visualization research toolkit. Its longer-term goal is to provide an extensible environment in which researchers can work with molecular structures and molecular-dynamics (MD) trajectories, while developers can contribute simulation-engine adapters, analyses and visualization modules.

> **Current capability boundary:** the present codebase contains molecular structure/geometry, interaction and network-analysis components, and GMA/NMA/MIC visualization implementations. The NMA66C ten-complex release demonstrates analysis and visualization of supplied docked coordinates. The current release does **not** yet provide a validated end-to-end MD simulation workflow or force-field/parameterization pipeline. OpenMM and GROMACS integrations are planned, not claimed as implemented.

## Current status

- Package metadata and a Python wheel have been built and locally audited.
- A clean-checkout test run passed 129 tests and skipped 169 dataset-backed tests because the external 1AAP dataset is not included.
- The selected maintainer test run passed 298 tests in Windows CPython 3.11 using a separate research workspace through `MOLARCH_TEST_DATA_ROOT`.
- The NMA66C ten-complex output bundle is maintained separately from the source package.
- This is research software in active development. APIs may change before a stable 1.0 release.

## Visualization gallery

The following examples illustrate three current MolArch visualization workflows for a computationally docked beta-sitosterol acetate pose modeled against protein coordinates based on PDB entry [1AAP](https://www.rcsb.org/structure/1AAP). PDB 1AAP is the X-ray structure of the protease inhibitor domain of the amyloid beta-protein precursor; it is not itself a beta-sitosterol acetate crystal complex. The ligand placement shown here is computational, not an experimentally observed ligand pose. These renderings do not independently establish binding affinity, experimentally validated interactions, or biological activity.

### GMA - integrated pocket visualization

![GMA V3 integrated pocket visualization](assets/gallery/gma-integrated-pocket.png)

GMA V3 presents the ligand and surrounding pocket context in an integrated structural view.

### MIC - 2D interaction circuit

![MIC V3 2D interaction circuit](assets/gallery/mic-2d-interaction-circuit.png)

MIC V3 presents the molecular interaction representation in a two-dimensional circuit layout.

### NMA - embedded molecular network

![NMA66C embedded molecular network](assets/gallery/nma66c-embedded-network.png)

NMA66C embeds the molecular interaction network in the protein structural context.

Protein structure reference: Hynes et al. (1990), [PDB DOI](https://doi.org/10.2210/pdb1AAP/pdb). RCSB PDB archive data are available under [CC0 1.0](https://www.rcsb.org/pages/usage-policy); attribution to the original structure authors is encouraged. The source and redistribution status of the ligand input and derived docked pose remain subject to the project's provenance review.

## Installation from a source checkout

Use Python 3.11 in a fresh environment. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The dependency lower bounds in `pyproject.toml` are aligned with versions observed in the current development environment. They are **not** a tested minimum-version compatibility matrix. The currently validated environment is Windows with CPython 3.11; Linux/macOS and other Python versions require separate validation.

## Run tests

```bash
python -m pytest -q
```

## Development layout

- `molarch/`  -  molecular structure, geometry, chemistry, interactions, networks and visualization components.
- `renderers/`  -  renderer entry modules, including GMA, NMA and MIC implementations.
- `scripts/`  -  development, preparation, rendering and validation workflows; not all scripts are stable public command-line interfaces.
- `tests/`  -  automated tests.
- `release_staging/`  -  local release staging area; not part of the installed package.

## MD roadmap

MolArch is intended to integrate established simulation engines rather than reimplement molecular dynamics algorithms. The planned sequence is:

1. Establish a stable molecular-system and provenance data model.
2. Add an OpenMM simulation adapter, with validated preparation, parameterization and system checks.
3. Add a GROMACS adapter and document executable/version requirements.
4. Standardize trajectory/topology access and analysis interfaces.
5. Extend GMA, NMA and MIC to time-dependent trajectory analysis.
6. Publish a versioned plugin API and contribution workflow.

These are roadmap items until implemented and validated in the repository.

## Scientific interpretation

A successful visualization or geometric contact calculation is not, by itself, evidence of favorable binding energetics, experimentally validated interactions, or a validated MD simulation. Methods, input provenance, parameterization choices and limitations must accompany research outputs.

## Data and provenance

The repository excludes raw local `data/` directories and full `outputs/` directories. A small selection of rendered preview figures is included under `assets/gallery/` to illustrate current visualization capabilities.

The provenance and redistribution review for the example molecular inputs, coordinates, and derived figures remains pending. The Apache 2.0 software license applies to the MolArch source code; it does not automatically grant rights to external molecular structures, datasets, coordinates, or generated figures. Verify applicable provenance and permissions before reusing or redistributing those materials.

## Contributing

Contribution guidelines, supported plugin interfaces, coding standards and continuous-integration checks will be published before the first community-facing development release. Until then, treat the internal module interfaces as provisional.

## License

MolArch source code distributed by this project is licensed under the Apache License 2.0. See [LICENSE](LICENSE).

This software license does not automatically cover external datasets, molecular structures, docked poses, generated figures, or third-party components. Those materials may have separate rights and licensing terms.
