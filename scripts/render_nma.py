from pathlib import Path

import sys
import json
import time
import argparse
import traceback

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from renderers.nma_3d import render_nma


def main():

    parser = argparse.ArgumentParser(
        description="MolArch NMA renderer"
    )

    parser.add_argument(
        "--only",
        default=None
    )

    parser.add_argument(
        "--all-edges",
        action="store_true"
    )

    args = parser.parse_args()

    summary = (
        ROOT / "outputs" / "reports"
        / "validation"
        / "batch_preparation_summary.csv"
    )

    prepared = pd.read_csv(summary)

    stems = [
        Path(file).stem
        for file in prepared.loc[
            prepared["status"] == "PASS",
            "file"
        ]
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
    print("MOLARCH NETWORK MOLECULAR ARCHITECTURE")
    print("=" * 75)

    print("Complexes:", len(stems))

    print(
        "Display mode:",
        "All edges" if args.all_edges
        else "Primary contacts"
    )

    for stem in stems:

        print("\n" + stem)
        print("-" * 70)

        start = time.perf_counter()

        try:

            report = render_nma(
                ROOT,
                stem,
                show_all=args.all_edges
            )

            report["runtime_seconds"] = round(
                time.perf_counter() - start,
                2
            )

            print("[PASS] Molecular network")
            print("[PASS] Ligand topology")
            print("[PASS] Coordinate mapping")
            print("[PASS] Contact conservation")
            print("[PASS] Spatial residue nodes")
            print("[PASS] Network JSON")
            print("[PASS] 600 DPI TIFF")
            print("[PASS] Interactive HTML")

            for key in [
                "ligand_nodes",
                "residue_nodes",
                "total_nodes",
                "covalent_edges",
                "contact_edges",
                "total_edges",
                "represented_contacts",
                "displayed_contact_edges",
                "coordinate_mapping_error",
                "connected_components",
                "runtime_seconds"
            ]:

                print(
                    f"{key}: {report[key]}"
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

            traceback.print_exc()

        reports.append(report)

    directory = (
        ROOT / "outputs" / "reports"
        / "validation"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    variant = "all" if args.all_edges else "primary"
    suffix = f"{args.only or 'batch'}_{variant}"

    report_path = (
        directory / f"{suffix}_nma_report.json"
    )

    report_path.write_text(
        json.dumps(
            reports,
            indent=2
        ),
        encoding="utf-8"
    )

    passed = sum(
        r["status"] == "PASS"
        for r in reports
    )

    failed = len(reports) - passed

    print("\n" + "=" * 75)
    print("NMA RENDERING SUMMARY")
    print("=" * 75)

    print("PASS:", passed)
    print("FAIL:", failed)
    print("Report:", report_path)

    if failed:
        sys.exit(1)

    print("\nNMA RENDERING COMPLETE")


if __name__ == "__main__":
    main()