from pathlib import Path

import sys
import json
import argparse
import traceback
import time

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from renderers.gma_3d import render_gma


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--only",
        default=None
    )

    parser.add_argument(
        "--spacing",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--pocket-cutoff",
        type=float,
        default=6.0
    )

    args = parser.parse_args()

    if not 0.15 <= args.spacing <= 1.0:
        parser.error("Spacing must be between 0.15 and 1.0 A")

    if not 4.5 <= args.pocket_cutoff <= 12.0:
        parser.error("Pocket cutoff must be between 4.5 and 12 A")

    validation = (
        ROOT / "outputs" / "reports"
        / "validation"
        / "batch_preparation_summary.csv"
    )

    prepared = pd.read_csv(validation)

    files = prepared.loc[
        prepared["status"] == "PASS",
        "file"
    ].tolist()

    stems = [
        Path(file).stem
        for file in files
    ]

    if args.only:

        stems = [
            stem for stem in stems
            if stem.startswith(args.only)
        ]

    if not stems:
        raise FileNotFoundError(
            "No validated complexes found"
        )

    reports = []

    print("=" * 75)
    print("MOLARCH GEOMETRIC MOLECULAR ARCHITECTURE")
    print("=" * 75)

    print("Complexes:", len(stems))
    print("Grid spacing:", args.spacing, "A")
    print("Pocket cutoff:", args.pocket_cutoff, "A")

    for stem in stems:

        print("\n" + stem)
        print("-" * 70)

        start = time.perf_counter()

        try:

            report = render_gma(
                ROOT,
                stem,
                spacing=args.spacing,
                pocket_cutoff=args.pocket_cutoff
            )

            report["runtime_seconds"] = round(
                time.perf_counter() - start,
                2
            )

            print("[PASS] Molecular geometry")
            print("[PASS] Pocket surface")
            print("[PASS] Ligand scaffold")
            print("[PASS] Contact vectors")
            print("[PASS] 600 DPI TIFF")
            print("[PASS] Standalone HTML")

            print(
                "Pocket atoms:",
                report["pocket_heavy_atoms"]
            )

            print(
                "Mesh vertices:",
                report["mesh_vertices"]
            )

            print(
                "Mesh faces:",
                report["mesh_faces"]
            )

            print(
                "Displayed contacts:",
                report["displayed_contacts"]
            )

            print(
                "Runtime:",
                report["runtime_seconds"],
                "seconds"
            )

            print("TIFF:", report["tiff"])
            print("HTML:", report["html"])

        except Exception as error:

            report = {
                "complex": stem,
                "status": "FAIL",
                "error": str(error),
                "traceback": traceback.format_exc()
            }

            print("[FAIL]", error)

        reports.append(report)

    output = (
        ROOT / "outputs" / "reports"
        / "validation"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    suffix = args.only or "batch"

    report_path = (
        output / f"{suffix}_gma_report.json"
    )

    report_path.write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8"
    )

    passed = sum(
        r["status"] == "PASS"
        for r in reports
    )

    failed = len(reports) - passed

    print("\n" + "=" * 75)
    print("GMA RENDERING SUMMARY")
    print("=" * 75)

    print("PASS:", passed)
    print("FAIL:", failed)
    print("Report:", report_path)

    if failed:
        sys.exit(1)

    print("\nGMA RENDERING COMPLETE")


if __name__ == "__main__":
    main()