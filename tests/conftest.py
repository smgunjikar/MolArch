import json
import os
from pathlib import Path

import pytest


DATA_BACKED_MODULES = {
    "test_mic_v3.py",
    "test_mic_v3_3d.py",
    "test_mic_v3_atlas.py",
    "test_mic_v3_atlas_upgrade.py",
    "test_mic_v3_final.py",
    "test_mic_v3_geometry.py",
    "test_mic_v3_portmap.py",
    "test_mic_v3_vector.py",
}

NMA_DATA_TESTS = {
    "test_real_dataset_style_contract",
    "test_real_dataset_geometry",
}

COMPLEX_ID = "1AAP"


def _data_root(config):
    configured = os.environ.get("MOLARCH_TEST_DATA_ROOT")

    if configured:
        return Path(configured).expanduser().resolve()

    return Path(str(config.rootpath)).resolve()


def _has_required_1aap_inputs(root):
    protein_dir = root / "data" / "normalized" / "proteins"
    ligand_dir = root / "data" / "normalized" / "ligands"
    unified_dir = (
        root / "outputs" / "intermediate" / "unified_interactions"
    )

    proteins = sorted(protein_dir.glob("1AAP*_protein.pdb"))

    if len(proteins) != 1:
        return False

    stem = proteins[0].stem.removesuffix("_protein")

    ligand = ligand_dir / f"{stem}_ligand.sdf"
    unified = unified_dir / f"{stem}_unified.json"

    if not ligand.is_file() or not unified.is_file():
        return False

    try:
        dataset = json.loads(unified.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False

    return (
        dataset.get("complex") == stem
        and dataset.get("status") == "PASS_UNIFIED_ANCHOR_MAPPING"
    )


def pytest_collection_modifyitems(session, config, items):
    root = _data_root(config)
    inputs_available = _has_required_1aap_inputs(root)

    skip_missing_data = pytest.mark.skip(
        reason=(
            "Requires the local 1AAP integration dataset. "
            "Set MOLARCH_TEST_DATA_ROOT to a workspace containing "
            "data/ and outputs/."
        )
    )

    for item in items:
        filename = Path(str(item.fspath)).name

        if filename in DATA_BACKED_MODULES:
            if hasattr(item.module, "ROOT"):
                item.module.ROOT = root

            if not inputs_available:
                item.add_marker(skip_missing_data)

        elif filename == "test_nma_v531_style.py":
            if hasattr(item.module, "ROOT"):
                item.module.ROOT = root

            if not inputs_available and item.name in NMA_DATA_TESTS:
                item.add_marker(skip_missing_data)