#!/usr/bin/env python3
"""Build a non-destructive, checksummed NMA66C ten-complex release candidate.

Run from the MolArch project root, or pass --root. The script discovers
production manifest records that contain a matched PNG, TIFF, HTML and JSON
report for each expected complex. It verifies source SHA-256 values against
the manifest, checks image dimensions/DPI/PNG-TIFF pixel equivalence, validates
report JSON, and copies assets into a new release_staging directory.

It never modifies or deletes source assets. It refuses to overwrite an existing
staging directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

EXPECTED_IDS = ("1AAP", "1BJ1", "1BND", "1NSI", "1P0I", "3QTK", "3UL9", "4M0F", "BACE2", "MAPT")
REQUIRED_FILE_KEYS = ("png", "tiff", "report", "html")
EXPECTED_SIZE = (4800, 3600)
DPI_TARGET = 600.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_inside_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Asset is outside project root: {path}") from exc
    return resolved


def resolve_manifest_asset(raw_path: str, root: Path) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RuntimeError("Manifest contains an empty asset path")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = ensure_inside_root(candidate, root)
    if not candidate.is_file():
        raise RuntimeError(f"Manifest asset is missing: {candidate}")
    return candidate


def parse_manifest_records(payload: Any) -> list[dict[str, Any]]:
    """Current controller writes a top-level list; allow a wrapped dict too."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("records", "results", "complexes", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def discover_candidates(root: Path) -> dict[str, list[dict[str, Any]]]:
    production_root = root / "outputs" / "reports" / "nma66c_production"
    if not production_root.is_dir():
        raise RuntimeError(f"Production manifest directory not found: {production_root}")

    candidates: dict[str, list[dict[str, Any]]] = {identifier: [] for identifier in EXPECTED_IDS}
    manifests = sorted(production_root.rglob("manifest.json"), key=lambda p: (p.parent.name, p.stat().st_mtime_ns))
    print(f"Production manifests discovered: {len(manifests)}")

    for manifest_path in manifests:
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            print(f"[WARN] Cannot parse {manifest_path.relative_to(root)}: {exc}")
            continue
        for record in parse_manifest_records(payload):
            identifier = str(record.get("complex", "")).strip().upper()
            if identifier not in candidates:
                continue
            files = record.get("files")
            if not isinstance(files, dict) or not all(key in files for key in REQUIRED_FILE_KEYS):
                continue
            if str(record.get("mode", "")).lower() != "embedded":
                continue
            if record.get("status") != "PASS_PRODUCTION_FILES":
                continue
            if not isinstance(files.get("html"), dict):
                continue
            if not isinstance(files.get("png"), dict) or not isinstance(files.get("tiff"), dict) or not isinstance(files.get("report"), dict):
                continue
            candidates[identifier].append({
                "record": record,
                "manifest_path": manifest_path,
                "sort_key": (manifest_path.parent.name, manifest_path.stat().st_mtime_ns),
            })

    return candidates


def validate_asset_entry(entry: dict[str, Any], root: Path, label: str) -> tuple[Path, str]:
    raw_path = entry.get("path")
    expected_hash = entry.get("sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
        raise RuntimeError(f"Missing/invalid SHA-256 in manifest for {label}: {raw_path}")
    path = resolve_manifest_asset(raw_path, root)
    actual_hash = sha256_file(path)
    if actual_hash.lower() != expected_hash.lower():
        raise RuntimeError(f"SHA-256 mismatch for {label}: {path}")
    return path, actual_hash


def image_metadata(path: Path, expected_format: str) -> dict[str, Any]:
    with Image.open(path) as image:
        actual_format = image.format
        if actual_format != expected_format:
            raise RuntimeError(f"Wrong image format for {path.name}: {actual_format}; expected {expected_format}")
        image.verify()
    with Image.open(path) as image:
        if image.size != EXPECTED_SIZE:
            raise RuntimeError(f"Wrong dimensions for {path.name}: {image.size}; expected {EXPECTED_SIZE}")
        dpi = image.info.get("dpi")
        if not dpi or len(dpi) != 2 or any(abs(float(value) - DPI_TARGET) > 1.0 for value in dpi):
            raise RuntimeError(f"Unexpected DPI metadata for {path.name}: {dpi}")
        return {
            "format": actual_format,
            "width_px": image.width,
            "height_px": image.height,
            "dpi": [float(dpi[0]), float(dpi[1])],
            "mode": image.mode,
            "compression": image.info.get("compression"),
            "size_bytes": path.stat().st_size,
        }


def validate_image_pair(png: Path, tiff: Path) -> dict[str, Any]:
    png_meta = image_metadata(png, "PNG")
    tiff_meta = image_metadata(tiff, "TIFF")
    with Image.open(png) as png_image, Image.open(tiff) as tiff_image:
        if png_image.mode != tiff_image.mode:
            raise RuntimeError(f"PNG/TIFF mode mismatch for {png.stem}")
        difference = ImageChops.difference(png_image, tiff_image)
        if any(channel.getbbox() is not None for channel in difference.split()):
            raise RuntimeError(f"PNG/TIFF pixel mismatch for {png.stem}")
    return {"png": png_meta, "tiff": tiff_meta, "pixel_equivalence": True}


def read_and_validate_report(path: Path, identifier: str) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if report.get("status") != "PASS_NMA66C_RENDER":
        raise RuntimeError(f"Unexpected rendering report status for {identifier}: {report.get('status')}")
    counts = report.get("counts") or {}
    if counts.get("unresolved") != 0:
        raise RuntimeError(f"Unresolved connections reported for {identifier}: {counts.get('unresolved')}")
    return report


def copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    copied_hash = sha256_file(destination)
    if copied_hash != expected_hash:
        raise RuntimeError(f"Copy verification failed: {destination}")


def markdown_readme(release_manifest: dict[str, Any]) -> str:
    lines = [
        "# MolArch NMA V6.6C — 10-complex research-output release candidate",
        "",
        f"Release candidate generated: {release_manifest['created_utc']}",
        "",
        "## Contents",
        "",
        "This package contains the selected matched PNG, TIFF, interactive HTML, and JSON rendering report for each of ten complexes. The package is a curated output bundle; it is not the complete MolArch source-code repository and does not contain all original input structures or docking preparation files.",
        "",
        "| Complex | Nodes | Core edges | Expanded edges | Surface vertices | Surface faces | PNG | TIFF | HTML |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in release_manifest["complexes"]:
        counts = item.get("counts", {})
        surface = item.get("surface", {})
        lines.append(
            f"| {item['complex']} | {counts.get('nodes', 'NA')} | {counts.get('core', 'NA')} | "
            f"{counts.get('expanded', 'NA')} | {surface.get('vertices', 'NA')} | "
            f"{surface.get('faces', 'NA')} | [PNG](figures/{item['complex']}/{item['complex']}_NMA66C.png) | "
            f"[TIFF](figures/{item['complex']}/{item['complex']}_NMA66C.tiff) | "
            f"[HTML](interactive/{item['complex']}.html) |"
        )
    lines += [
        "",
        "## Rendering and interpretation",
        "",
        "The selected visualizations were generated in NMA V6.6C embedded mode from docked molecular coordinates. Node and edge counts describe the rendered computational network. Proximity contacts are geometric candidate relationships; they must not be interpreted as experimentally established binding interactions, binding affinity, or binding energetics.",
        "",
        "The PNG and TIFF files are expected to be 4800 × 3600 pixels with approximately 600 DPI metadata. TIFF files retain the compression metadata recorded by Pillow. PNG/TIFF pixel equivalence was checked during staging.",
        "",
        "## Validation status",
        "",
        "- Production-controller status: `PASS_PRODUCTION_FILES` for all ten selected records.",
        "- Rendering-report status: `PASS_NMA66C_RENDER` and zero unresolved connections for all ten reports.",
        "- Source file SHA-256 values were checked against the production manifests; copied files are re-hashed.",
        "- The project developer reported that the ten HTML visualizations open and work; the production manifests themselves label HTML export as `EXPORTED_NOT_BROWSER_VALIDATED`. Browser validation is therefore reported as a developer-reported manual check, not as an automated test result.",
        "- `scientific_validation` is not established by image/render checks. Independent scientific validation remains outside the scope of this output-packaging step.",
        "",
        "## Before public deposition",
        "",
        "Complete `documentation/data_provenance.md` with authoritative structure identifiers and citations, ligand source and docked-pose provenance, preparation/normalization steps, software versions, and any applicable third-party terms. Add an appropriate license only after ownership and redistribution rights are confirmed.",
        "",
        "See `documentation/methodology.md`, `documentation/limitations.md`, `documentation/data_provenance.md`, `release_manifest.json`, and `SHA256SUMS.txt`.",
        "",
    ]
    return "\n".join(lines)


def write_documentation(destination: Path) -> None:
    docs = destination / "documentation"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "methodology.md").write_text(
        "# Methodology summary\n\n"
        "This release packages the NMA V6.6C embedded-mode rendering outputs and their corresponding per-complex JSON reports. The visualization is derived from docked ligand/protein coordinate inputs and the project's computational network construction and surface-rendering pipeline.\n\n"
        "The release manifest records per-complex node/edge counts and available surface statistics directly from the rendering reports. The figure files are outputs of a visualization workflow; this package does not independently reproduce ligand docking, protein preparation, protonation, or upstream interaction classification. Those upstream steps must be documented from the project records before claiming end-to-end reproducibility.\n\n"
        "The report's `lp`, `pp`, `core`, and `expanded` fields are retained as reported by the software. Consult the corresponding MolArch implementation and project methods documentation for exact algorithmic definitions before using these terms in a manuscript.\n",
        encoding="utf-8",
    )
    (docs / "limitations.md").write_text(
        "# Limitations and interpretation boundaries\n\n"
        "1. A successful rendering status establishes that the visualization pipeline completed; it does not establish biological validity.\n"
        "2. Geometric proximity or network edges are not, by themselves, proof of hydrogen bonding, hydrophobic contribution, favorable binding energy, affinity, or experimentally observed interaction.\n"
        "3. Docked coordinates are computational poses unless an independent experimental structure establishes otherwise.\n"
        "4. Browser behavior was reported by the project developer as working; the controller manifests still mark HTML exports as `EXPORTED_NOT_BROWSER_VALIDATED`. No automated browser test is claimed here.\n"
        "5. Image metadata, checksums, and pixel equivalence validate file integrity and consistency, not the correctness of the molecular model.\n"
        "6. The package does not include all upstream source structures, preparation artifacts, docking settings, or a complete environment lock. It is not yet a fully self-contained reproduction package.\n",
        encoding="utf-8",
    )
    (docs / "data_provenance.md").write_text(
        "# Data provenance — completion required before public deposition\n\n"
        "This file is intentionally a checklist/template. Do not publish the dataset as a fully reproducible research release until each item is completed and reviewed.\n\n"
        "## Complexes and source structures\n\n"
        "For each complex (1AAP, 1BJ1, 1BND, 1NSI, 1P0I, 3QTK, 3UL9, 4M0F, BACE2, MAPT), record: (a) authoritative source structure identifier and version/date; (b) original structure citation; (c) chain/residue selections; (d) any missing-residue/alternate-location handling; and (e) source URL or archive accession.\n\n"
        "## Ligand and docked poses\n\n"
        "Record the beta-sitosterol acetate ligand source, canonical identity (including stereochemistry), preparation method, docking engine/version, receptor preparation, protonation/pH assumptions, search-space definition, scoring settings, and exact provenance of each pose. Do not imply that docked poses are experimentally determined.\n\n"
        "## Processing and software\n\n"
        "Record normalization and hydrogen-addition steps, the interaction-generation/classification steps, exact MolArch Git commit or source archive checksum, Python and package versions, command lines, and any external resources.\n\n"
        "## Rights and attribution\n\n"
        "Check applicable database terms and software/data licenses. Add source-structure citations and ligand-source attribution. Select a dataset license only after verifying rights to redistribute all embedded/derived content.\n\n"
        "## Review state\n\n"
        "Status: INCOMPLETE — provenance review required before public DOI/release.\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="MolArch project root")
    parser.add_argument("--output", type=Path, default=None, help="Staging output directory; default: <root>/release_staging/NMA66C_10_Complexes_v0.1.0")
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"Project root does not exist: {root}")
    output = args.output or (root / "release_staging" / "NMA66C_10_Complexes_v0.1.0")
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    ensure_inside_root(output, root)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing staging directory: {output}\nChoose a new --output path; source files were not modified.")

    print("MolArch NMA66C release staging builder v1.0")
    print("Project root:", root)
    print("Staging target:", output)
    candidates = discover_candidates(root)

    selected: dict[str, dict[str, Any]] = {}
    for identifier in EXPECTED_IDS:
        options = candidates[identifier]
        if not options:
            raise RuntimeError(f"No complete embedded production record with PNG/TIFF/HTML/report found for {identifier}")
        selected[identifier] = max(options, key=lambda item: item["sort_key"])

    if len(selected) != len(EXPECTED_IDS):
        raise RuntimeError("Expected exactly ten unique complexes")

    # Verify all source assets before creating the target directory.
    prepared: list[dict[str, Any]] = []
    print("\nVerifying selected source assets...")
    for index, identifier in enumerate(EXPECTED_IDS, start=1):
        selected_item = selected[identifier]
        record = selected_item["record"]
        paths: dict[str, Path] = {}
        hashes: dict[str, str] = {}
        for key in REQUIRED_FILE_KEYS:
            paths[key], hashes[key] = validate_asset_entry(record["files"][key], root, f"{identifier}/{key}")

        image_pair = validate_image_pair(paths["png"], paths["tiff"])
        report = read_and_validate_report(paths["report"], identifier)
        html_size = paths["html"].stat().st_size
        if html_size <= 0:
            raise RuntimeError(f"HTML is empty for {identifier}")

        prepared.append({
            "complex": identifier,
            "mode": "embedded",
            "production_status": record.get("status"),
            "html_export_status": record.get("html_status", "UNKNOWN"),
            "browser_validation": "DEVELOPER_REPORTED_WORKING; NOT_AUTOMATED",
            "scientific_validation": bool(record.get("scientific_validation", False)),
            "source_manifest": str(selected_item["manifest_path"].relative_to(root)).replace("\\", "/"),
            "source_run": selected_item["manifest_path"].parent.name,
            "counts": report.get("counts", {}),
            "surface": report.get("surface", {}),
            "graphics": report.get("graphics", {}),
            "image_validation": image_pair,
            "files": {
                "png": {"source": str(paths["png"].relative_to(root)).replace("\\", "/"), "sha256": hashes["png"], "size_bytes": paths["png"].stat().st_size},
                "tiff": {"source": str(paths["tiff"].relative_to(root)).replace("\\", "/"), "sha256": hashes["tiff"], "size_bytes": paths["tiff"].stat().st_size},
                "html": {"source": str(paths["html"].relative_to(root)).replace("\\", "/"), "sha256": hashes["html"], "size_bytes": html_size},
                "report": {"source": str(paths["report"].relative_to(root)).replace("\\", "/"), "sha256": hashes["report"], "size_bytes": paths["report"].stat().st_size},
            },
            "_paths": paths,
            "_hashes": hashes,
        })
        print(f"[{index}/10] {identifier}: source hashes PASS; PNG/TIFF 4800x3600 ~600 DPI; pixel equivalence PASS; report PASS")

    output.mkdir(parents=True, exist_ok=False)
    all_copied: list[Path] = []
    release_records: list[dict[str, Any]] = []

    print("\nCopying verified assets into staging...")
    for item in prepared:
        identifier = item["complex"]
        destinations = {
            "png": output / "figures" / identifier / f"{identifier}_NMA66C.png",
            "tiff": output / "figures" / identifier / f"{identifier}_NMA66C.tiff",
            "html": output / "interactive" / f"{identifier}.html",
            "report": output / "reports" / f"{identifier}.json",
        }
        release_item = {key: value for key, value in item.items() if not key.startswith("_")}
        release_item["release_files"] = {}
        for key, destination in destinations.items():
            copy_verified(item["_paths"][key], destination, item["_hashes"][key])
            relative = destination.relative_to(output).as_posix()
            release_item["release_files"][key] = {
                "path": relative,
                "sha256": item["_hashes"][key],
                "size_bytes": destination.stat().st_size,
            }
            all_copied.append(destination)
        release_records.append(release_item)
        print(f"[PASS] {identifier}: PNG, TIFF, HTML, JSON copied and re-hashed")

    release_manifest = {
        "package": "MolArch NMA V6.6C 10-complex research-output release candidate",
        "release_candidate": "0.1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rendering_mode": "embedded",
        "expected_complexes": list(EXPECTED_IDS),
        "complex_count": len(release_records),
        "file_count": len(all_copied),
        "validation": {
            "source_manifest_sha256_match": True,
            "copied_file_sha256_match": True,
            "png_tiff_dimensions": list(EXPECTED_SIZE),
            "dpi_target": DPI_TARGET,
            "png_tiff_pixel_equivalence": True,
            "render_reports_pass": True,
            "unresolved_connections_zero": True,
            "browser_validation": "DEVELOPER_REPORTED_WORKING; NOT_AUTOMATED",
            "scientific_validation": False,
            "data_provenance_review": "INCOMPLETE; REQUIRED BEFORE PUBLIC DEPOSITION",
        },
        "complexes": release_records,
    }

    (output / "release_manifest.json").write_text(json.dumps(release_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_documentation(output)
    (output / "README.md").write_text(markdown_readme(release_manifest), encoding="utf-8")

    # Hash every package file except SHA256SUMS.txt itself.
    package_files = sorted(path for path in output.rglob("*") if path.is_file())
    sums_lines = [f"{sha256_file(path)}  {path.relative_to(output).as_posix()}" for path in package_files]
    (output / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    total_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    print("\n========== RELEASE STAGING COMPLETE ==========")
    print("Complexes:", len(release_records), "/ 10")
    print("Assets:", len(all_copied), "(10 each of PNG, TIFF, HTML, JSON)")
    print("Package files including documentation:", len([p for p in output.rglob("*") if p.is_file()]))
    print("Total size GiB:", round(total_bytes / (1024 ** 3), 3))
    print("Staging directory:", output)
    print("Release manifest:", output / "release_manifest.json")
    print("Checksums:", output / "SHA256SUMS.txt")
    print("PUBLICATION STATUS: NOT READY — complete data provenance and rights review first.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Source project files were not modified.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"RELEASE BUILD FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
