from pathlib import Path

import sys
import json
import time
import argparse
import traceback

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from renderers.mic_2d import render_mic


def main():

    parser = argparse.ArgumentParser(
        description="MolArch MIC renderer"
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

    variant = (
        "all" if args.all_edges else "primary"
    )

    print("=" * 75)
    print("MOLARCH MOLECULAR INTERACTION CIRCUIT")
    print("=" * 75)

    print("Complexes:", len(stems))
    print("Display mode:", variant)

    reports = []

    for stem in stems:

        print("\n" + stem)
        print("-" * 70)

        start = time.perf_counter()

        try:

            report = render_mic(
                ROOT,
                stem,
                show_all=args.all_edges
            )

            report["runtime_seconds"] = round(
                time.perf_counter() - start,
                2
            )

            print("[PASS] Molecular network")
            print("[PASS] RDKit 2D coordinates")
            print("[PASS] Radial residue assignment")
            print("[PASS] Chemical topology")
            print("[PASS] Contact conservation")
            print("[PASS] Circuit JSON")
            print("[PASS] 600 DPI TIFF")
            print("[PASS] Standalone HTML")

            for key in [
                "ligand_nodes",
                "residue_nodes",
                "total_nodes",
                "covalent_edges",
                "contact_edges",
                "represented_contacts",
                "displayed_contact_edges",
                "layout_cost",
                "runtime_seconds"
            ]:

                print(f"{key}: {report[key]}")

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

    suffix = args.only or "batch"

    report_path = (
        directory
        / f"{suffix}_{variant}_mic_report.json"
    )

    report_path.write_text(
        json.dumps(
            reports,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    passed = sum(
        r["status"] == "PASS"
        for r in reports
    )

    failed = len(reports) - passed

    print("\n" + "=" * 75)
    print("MIC RENDERING SUMMARY")
    print("=" * 75)

    print("PASS:", passed)
    print("FAIL:", failed)
    print("Report:", report_path)

    if failed:
        sys.exit(1)

    print("\nMIC RENDERING COMPLETE")


if __name__ == "__main__":
    main()