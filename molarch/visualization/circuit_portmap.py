
"""
MolArch MIC V3 PortMap.

Native SVG molecular depiction with atom-specific
ports and residue-grouped interaction records.

No long interaction routes across molecular bonds.
No changes to original molecular coordinates.
"""

from collections import defaultdict
from xml.etree import ElementTree as ET

import math
import numpy as np

from molarch.visualization.circuit_vector import (
    SVG_NS,
    INK,
    MUTED,
    tag,
    element,
    text,
    require,
    interaction_style,
    native_ligand_svg,
    group_interactions,
)


def assign_ports(rows):

    grouped = defaultdict(list)

    for row in rows:

        index = int(row["ligand_index"])

        grouped[index].append(row)

    ports = {}

    for number, index in enumerate(
        sorted(grouped), start=1
    ):

        records = grouped[index]

        ports[index] = {
            "port_id": f"P{number:02d}",
            "ligand_index": index,
            "element": records[0]["ligand_element"],
            "records": records,
            "interaction_ids": [
                row["interaction_id"]
                for row in records
            ],
        }

    return ports


def point_segment_distance(point, start, end):

    point = np.asarray(point, dtype=float)
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    delta = end - start

    denominator = float(np.dot(delta, delta))

    if denominator <= 1e-12:

        return float(
            np.linalg.norm(point - start)
        )

    t = np.clip(
        np.dot(point - start, delta)
        / denominator,
        0.0,
        1.0,
    )

    return float(
        np.linalg.norm(
            point - (start + t * delta)
        )
    )


def place_port_labels(
    mol,
    anchors,
    ports,
    bounds,
    radius=21,
):

    placed = []

    xmin, ymin, xmax, ymax = bounds

    bonds = [
        (
            anchors[b.GetBeginAtomIdx()],
            anchors[b.GetEndAtomIdx()],
        )
        for b in mol.GetBonds()
    ]

    for index, port in ports.items():

        origin = np.asarray(
            anchors[index],
            dtype=float,
        )

        candidates = []

        for distance in (48, 65, 85, 110, 145):

            for angle in np.linspace(
                0,
                2 * math.pi,
                48,
                endpoint=False,
            ):

                point = origin + distance * np.array([
                    math.cos(angle),
                    math.sin(angle),
                ])

                x, y = point

                if not (
                    xmin + radius <= x <= xmax - radius
                    and
                    ymin + radius <= y <= ymax - radius
                ):
                    continue

                atom_clearance = min(
                    np.linalg.norm(
                        point - np.asarray(anchor)
                    )
                    for anchor in anchors.values()
                )

                bond_clearance = min(
                    (
                        point_segment_distance(
                            point, a, b
                        )
                        for a, b in bonds
                    ),
                    default=float("inf"),
                )

                label_clearance = min(
                    (
                        np.linalg.norm(
                            point - np.asarray(
                                item["label_position"]
                            )
                        )
                        for item in placed
                    ),
                    default=float("inf"),
                )

                if atom_clearance < radius + 8:
                    continue

                if bond_clearance < radius + 6:
                    continue

                if label_clearance < 2 * radius + 10:
                    continue

                score = (
                    min(atom_clearance, 80)
                    + min(bond_clearance, 80)
                    + min(label_clearance, 100) * 0.3
                    - distance * 0.5
                )

                candidates.append(
                    (score, point)
                )

            if candidates:
                break

        require(
            bool(candidates),
            f"Cannot place port {port['port_id']}",
        )

        _, best = max(
            candidates,
            key=lambda item: item[0],
        )

        placed.append({
            "port_id": port["port_id"],
            "ligand_index": index,
            "atom_position": list(
                map(float, origin)
            ),
            "label_position": list(
                map(float, best)
            ),
            "radius": radius,
            "interaction_ids": port["interaction_ids"],
        })

    return placed


def validate_port_labels(labels):

    for i, a in enumerate(labels):

        for b in labels[i + 1:]:

            distance = np.linalg.norm(
                np.asarray(a["label_position"])
                - np.asarray(b["label_position"])
            )

            require(
                distance >= a["radius"] + b["radius"],
                "Port label collision",
            )

    return True


def draw_port(parent, placement, port):

    ax, ay = placement["atom_position"]
    lx, ly = placement["label_position"]

    radius = placement["radius"]

    records = port["records"]

    colors = list(dict.fromkeys(
        interaction_style(row)[0]
        for row in records
    ))

    group = element(
        parent,
        "g",
        data_port_id=port["port_id"],
        data_ligand_index=port["ligand_index"],
        data_interaction_ids=" ".join(
            port["interaction_ids"]
        ),
    )

    element(
        group,
        "line",
        x1=ax,
        y1=ay,
        x2=lx,
        y2=ly,
        stroke="#8293A2",
        stroke_width=1.6,
    )

    element(
        group,
        "circle",
        cx=ax,
        cy=ay,
        r=7,
        fill="none",
        stroke=colors[0],
        stroke_width=2.4,
    )

    if len(colors) > 1:

        element(
            group,
            "circle",
            cx=ax,
            cy=ay,
            r=11,
            fill="none",
            stroke=colors[1],
            stroke_width=2,
            stroke_dasharray="4 3",
        )

    element(
        group,
        "circle",
        cx=lx,
        cy=ly,
        r=radius,
        fill="#FFFFFF",
        stroke=INK,
        stroke_width=2,
    )

    text(
        group,
        lx,
        ly + 5,
        port["port_id"],
        size=15,
        weight="bold",
        anchor="middle",
    )


def build_record_rows(groups):

    result = []

    for residue, records in groups.items():

        for i, row in enumerate(records):

            result.append({
                "residue": residue,
                "first": i == 0,
                "record": row,
            })

    return result


def build_portmap(
    mol,
    report,
    identifier,
    atom_indices=False,
):

    width = 1800

    rows = report["interactions"]

    require(
        len(rows) == len({
            row["interaction_id"]
            for row in rows
        }),
        "Duplicate interaction IDs",
    )

    for row in rows:

        index = int(row["ligand_index"])

        require(
            0 <= index < mol.GetNumAtoms(),
            "Invalid ligand index",
        )

        require(
            mol.GetAtomWithIdx(index).GetSymbol()
            == row["ligand_element"],
            "Ligand element mismatch",
        )

    groups = group_interactions(rows)

    ports = assign_ports(rows)

    table_rows = build_record_rows(groups)

    row_height = 58

    table_y = 815

    height = max(
        1350,
        table_y + 70
        + len(table_rows) * row_height
        + 120,
    )

    root = ET.Element(
        tag("svg"),
        {
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "version": "1.1",
        },
    )

    element(
        root,
        "rect",
        x=0,
        y=0,
        width=width,
        height=height,
        fill="#FFFFFF",
    )

    text(
        root, 45, 58,
        "MolArch MIC V3 PortMap",
        size=40,
        weight="bold",
    )

    text(
        root, 45, 91,
        f"Molecular Interaction Circuit | {identifier}",
        size=22,
        color=MUTED,
    )

    text(
        root, width / 2, 155,
        "Atom-resolved molecular interaction map",
        size=26,
        weight="bold",
        anchor="middle",
    )

    text(
        root, width / 2, 190,
        report["depiction"]["signature"]["formula"],
        size=22,
        color=MUTED,
        anchor="middle",
    )

    ligand_svg, local_anchors = native_ligand_svg(
        mol,
        width=1450,
        height=570,
        atom_indices=atom_indices,
    )

    offset_x = 175
    offset_y = 205

    anchors = {
        i: (
            x + offset_x,
            y + offset_y,
        )
        for i, (x, y) in local_anchors.items()
    }

    ligand_layer = element(
        root,
        "g",
        id="native-ligand",
        transform=(
            f"translate({offset_x},{offset_y})"
        ),
    )

    for child in ligand_svg:

        ligand_layer.append(child)

    placements = place_port_labels(
        mol,
        anchors,
        ports,
        bounds=(45, 205, 1755, 785),
    )

    validate_port_labels(placements)

    marker_layer = element(
        root,
        "g",
        id="atom-ports",
    )

    for placement in placements:

        index = placement["ligand_index"]

        draw_port(
            marker_layer,
            placement,
            ports[index],
        )

    text(
        root, 45, table_y - 18,
        "Residue-grouped interaction register",
        size=25,
        weight="bold",
    )

    columns = {
        "port": 65,
        "interaction": 180,
        "residue": 330,
        "protein_atom": 535,
        "ligand_atom": 735,
        "type": 920,
        "distance": 1280,
        "detail": 1450,
    }

    headers = {
        "port": "Port",
        "interaction": "Record",
        "residue": "Residue",
        "protein_atom": "Protein atom",
        "ligand_atom": "Ligand atom",
        "type": "Interaction",
        "distance": "Distance",
        "detail": "Geometry",
    }

    element(
        root,
        "rect",
        x=45,
        y=table_y,
        width=1710,
        height=48,
        rx=7,
        fill="#EDF2F6",
    )

    for key, value in headers.items():

        text(
            root,
            columns[key],
            table_y + 30,
            value,
            size=18,
            weight="bold",
        )

    rendered_ids = []

    for i, item in enumerate(table_rows):

        row = item["record"]

        index = int(row["ligand_index"])

        port = ports[index]

        color, label = interaction_style(row)

        y = table_y + 48 + i * row_height

        group = element(
            root,
            "g",
            data_interaction_id=row["interaction_id"],
            data_port_id=port["port_id"],
            data_ligand_index=index,
        )

        element(
            group,
            "rect",
            x=45,
            y=y,
            width=1710,
            height=row_height,
            fill=(
                "#FFFFFF"
                if i % 2 == 0
                else "#F7F9FB"
            ),
        )

        if item["first"]:

            element(
                group,
                "line",
                x1=45,
                y1=y,
                x2=1755,
                y2=y,
                stroke="#C8D4DE",
                stroke_width=1.5,
            )

        baseline = y + 35

        values = {
            "port": port["port_id"],
            "interaction": f"I{row['number']:02d}",
            "residue": row["protein_residue"],
            "protein_atom": row["protein_atom"],
            "ligand_atom": (
                f"{row['ligand_element']}[{index}]"
            ),
            "type": label,
            "distance": f"{row['distance_A']:.2f} Å",
            "detail": "—",
        }

        if row["interaction_type"] == "geometric_overlap":

            values["detail"] = (
                f"Overlap {row['overlap_A']:.2f} Å"
            )

        elif row.get("DHA_angle_deg") is not None:

            values["detail"] = (
                f"D–H···A {row['DHA_angle_deg']:.1f}°"
            )

        for key, value in values.items():

            text(
                group,
                columns[key],
                baseline,
                value,
                size=17,
                color=color if key == "type" else INK,
                weight=(
                    "bold"
                    if key in {"port", "interaction"}
                    else "normal"
                ),
            )

        rendered_ids.append(row["interaction_id"])

    warnings = sum(
        row["interaction_type"] == "geometric_overlap"
        for row in rows
    )

    text(
        root,
        width / 2,
        height - 82,
        (
            f"Atoms: {mol.GetNumAtoms()} | "
            f"Bonds: {mol.GetNumBonds()} | "
            f"Ports: {len(ports)} | "
            f"Candidates: {len(rows) - warnings} | "
            f"Warnings: {warnings}"
        ),
        size=20,
        anchor="middle",
    )

    text(
        root,
        width / 2,
        height - 48,
        (
            "Matching port IDs identify the same "
            "ligand atom. Distances originate from "
            "the docked 3D pose."
        ),
        size=17,
        color=MUTED,
        anchor="middle",
    )

    text(
        root,
        width / 2,
        height - 20,
        (
            "Computational candidates; protonation "
            "and topology require validation."
        ),
        size=17,
        color=MUTED,
        anchor="middle",
    )

    require(
        sorted(rendered_ids)
        == sorted(
            row["interaction_id"]
            for row in rows
        ),
        "Missing interaction records",
    )

    require(
        not list(root.iter(tag("image"))),
        "Raster content detected",
    )

    layout = {
        "status": "PASS_MIC_V3_PORTMAP_LAYOUT",
        "canvas": [width, height],
        "native_vector": True,
        "embedded_raster_images": 0,
        "ligand_atoms": mol.GetNumAtoms(),
        "ligand_bonds": mol.GetNumBonds(),
        "residue_groups": len(groups),
        "interaction_records": len(rows),
        "rendered_records": len(rendered_ids),
        "unique_ports": len(ports),
        "shared_ports": sum(
            len(port["records"]) > 1
            for port in ports.values()
        ),
        "long_interaction_routes": 0,
        "port_collision_check": True,
        "global_bond_crossing_free_verified": False,
        "ports": placements,
        "rendered_interaction_ids": rendered_ids,
        "visual_acceptance": False,
        "publication_ready": False,
    }

    return ET.tostring(
        root,
        encoding="utf-8",
        xml_declaration=True,
    ), layout
