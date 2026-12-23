
"""
MolArch MIC V3 native vector circuit engine.

Scientific properties:
- Original ligand atom identities preserved.
- Native RDKit SVG molecular depiction.
- Residue-grouped interaction terminals.
- Individual interaction records retained.
- Explicit atom-specific terminal markers.
- Orthogonal external routing.
- No modification of docked coordinates.
"""

from collections import defaultdict, Counter
from copy import deepcopy
from xml.etree import ElementTree as ET

import math
import numpy as np

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


SVG_NS = "http://www.w3.org/2000/svg"

ET.register_namespace("", SVG_NS)

WIDTH = 1800
HEIGHT = 1350

INK = "#253746"
MUTED = "#60788E"

COLORS = {
    "HBAcceptor": "#32965D",
    "HBDonor": "#32965D",
    "Hydrophobic": "#C58B24",
    "VdWContact": "#8197A8",
    "geometric_overlap": "#D94848",
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def tag(name):

    return f"{{{SVG_NS}}}{name}"


def element(parent, name, **attributes):

    attributes = {
        key.replace("_", "-"): str(value)
        for key, value in attributes.items()
    }

    return ET.SubElement(
        parent,
        tag(name),
        attributes,
    )


def text(parent, x, y, value,
         size=20, color=INK,
         weight="normal", anchor="start"):

    node = element(
        parent,
        "text",
        x=x,
        y=y,
        fill=color,
        font_size=size,
        font_family="Arial, sans-serif",
        font_weight=weight,
        text_anchor=anchor,
    )

    node.text = str(value)

    return node


def interaction_style(row):

    kind = row["interaction_type"]

    if kind == "geometric_overlap":

        overlap = float(row["overlap_A"])

        if overlap >= 0.60:
            return "#D94848", "Large overlap warning"

        return "#E88B32", "Overlap warning"

    if kind in {"HBAcceptor", "HBDonor"}:
        return "#32965D", "H-bond candidate"

    if kind == "Hydrophobic":
        return "#C58B24", "Hydrophobic candidate"

    if kind == "VdWContact":
        return "#8197A8", "Geometric proximity"

    return "#718096", kind


def native_ligand_svg(
    mol,
    width=1040,
    height=650,
    atom_indices=False,
):

    drawing_mol = Chem.Mol(mol)

    drawer = rdMolDraw2D.MolDraw2DSVG(
        width,
        height,
    )

    options = drawer.drawOptions()

    options.clearBackground = False
    options.addAtomIndices = atom_indices
    options.addStereoAnnotation = True
    options.bondLineWidth = 2.2
    options.padding = 0.10

    drawer.DrawMolecule(drawing_mol)

    anchors = {}

    for i in range(mol.GetNumAtoms()):

        point = drawer.GetDrawCoords(i)

        anchors[i] = (
            float(point.x),
            float(point.y),
        )

    drawer.FinishDrawing()

    svg = ET.fromstring(
        drawer.GetDrawingText()
    )

    require(
        len(anchors) == mol.GetNumAtoms(),
        "Incomplete atom anchor mapping",
    )

    for x, y in anchors.values():

        require(
            math.isfinite(x) and math.isfinite(y),
            "Nonfinite drawing coordinate",
        )

        require(
            0 <= x <= width and 0 <= y <= height,
            "Drawing anchor outside ligand viewport",
        )

    require(
        not list(svg.iter(tag("image"))),
        "RDKit depiction contains raster images",
    )

    return svg, anchors


def group_interactions(rows):

    groups = defaultdict(list)

    for row in rows:

        groups[row["protein_residue"]].append(
            deepcopy(row)
        )

    for residue in groups:

        groups[residue].sort(
            key=lambda row: row["number"]
        )

    return dict(groups)


def build_cards(groups, anchors):

    left = []
    right = []

    for residue, rows in groups.items():

        mean_x = np.mean([
            anchors[row["ligand_index"]][0]
            for row in rows
        ])

        target = left if mean_x < WIDTH / 2 else right

        target.append((residue, rows))

    cards = []

    for side, entries in [
        ("left", left),
        ("right", right),
    ]:

        entries.sort(
            key=lambda item: np.mean([
                anchors[row["ligand_index"]][1]
                for row in item[1]
            ])
        )

        heights = [
            70 + 94 * len(rows)
            for _, rows in entries
        ]

        gap = 30

        total = sum(heights) + gap * max(
            len(entries) - 1, 0
        )

        require(
            total <= 920,
            f"Too many interaction rows on {side}",
        )

        y = 180 + (920 - total) / 2

        for (residue, rows), height in zip(
            entries, heights
        ):

            cards.append({
                "residue": residue,
                "rows": rows,
                "side": side,
                "x": 30 if side == "left" else 1450,
                "y": float(y),
                "width": 320,
                "height": height,
            })

            y += height + gap

    return cards


def validate_cards(cards):

    for i, a in enumerate(cards):

        require(
            a["x"] >= 0
            and a["y"] >= 0
            and a["x"] + a["width"] <= WIDTH
            and a["y"] + a["height"] <= HEIGHT,
            "Card outside canvas",
        )

        for b in cards[i + 1:]:

            overlap = (
                a["x"] < b["x"] + b["width"]
                and a["x"] + a["width"] > b["x"]
                and a["y"] < b["y"] + b["height"]
                and a["y"] + a["height"] > b["y"]
            )

            require(
                not overlap,
                "Residue cards overlap",
            )

    return True


def draw_card(parent, card):

    x = card["x"]
    y = card["y"]
    w = card["width"]
    h = card["height"]

    group = element(
        parent,
        "g",
        data_residue=card["residue"],
    )

    element(
        group,
        "rect",
        x=x,
        y=y,
        width=w,
        height=h,
        rx=14,
        fill="#FFFFFF",
        stroke="#B9C8D4",
        stroke_width=1.8,
    )

    text(
        group, x + 20, y + 32,
        card["residue"],
        size=24,
        weight="bold",
    )

    text(
        group, x + 20, y + 54,
        f"{len(card['rows'])} interaction records",
        size=15,
        color=MUTED,
    )

    ports = {}

    for i, row in enumerate(card["rows"]):

        ry = y + 72 + 94 * i

        color, label = interaction_style(row)

        element(
            group,
            "rect",
            x=x + 13,
            y=ry,
            width=4,
            height=72,
            rx=2,
            fill=color,
        )

        number = f"I{row['number']:02d}"

        text(
            group, x + 25, ry + 17,
            f"{number}  {row['protein_atom']}",
            size=18,
            weight="bold",
        )

        text(
            group, x + 25, ry + 38,
            label,
            size=16,
            color=color,
        )

        atom = (
            f"{row['ligand_element']}"
            f"[{row['ligand_index']}]"
        )

        text(
            group, x + 25, ry + 58,
            f"{row['distance_A']:.2f} Å | {atom}",
            size=16,
        )

        if row["interaction_type"] == "geometric_overlap":

            detail = (
                f"Overlap: {row['overlap_A']:.2f} Å"
            )

        elif row.get("DHA_angle_deg") is not None:

            detail = (
                f"D–H···A: "
                f"{row['DHA_angle_deg']:.1f}°"
            )

        else:

            detail = ""

        if detail:

            text(
                group, x + 25, ry + 78,
                detail,
                size=14,
                color=MUTED,
            )

        px = (
            x + w
            if card["side"] == "left"
            else x
        )

        py = ry + 34

        ports[row["interaction_id"]] = (px, py)

        element(
            group,
            "circle",
            cx=px,
            cy=py,
            r=5,
            fill=color,
        )

    return ports


def segment_distance(point, a, b):

    point = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    ab = b - a

    denominator = float(np.dot(ab, ab))

    if denominator <= 1e-12:
        return float(np.linalg.norm(point - a))

    t = np.clip(
        np.dot(point - a, ab) / denominator,
        0.0,
        1.0,
    )

    return float(
        np.linalg.norm(point - (a + t * ab))
    )


def choose_escape(
    anchor,
    atom_index,
    anchors,
    mol,
    side,
):

    """
    Select a short terminal segment using
    local bond and atom clearance.

    This is a routing heuristic, not a
    guarantee of globally crossing-free paths.
    """

    origin = np.asarray(anchor, dtype=float)

    candidates = []

    preferred = (
        math.pi if side == "left" else 0.0
    )

    for angle in np.linspace(
        0, 2 * math.pi, 24, endpoint=False
    ):

        direction = np.array([
            math.cos(angle),
            math.sin(angle),
        ])

        endpoint = origin + 32 * direction

        clearance = float("inf")

        for idx, point in anchors.items():

            if idx == atom_index:
                continue

            clearance = min(
                clearance,
                segment_distance(
                    point, origin, endpoint
                ),
            )

        for bond in mol.GetBonds():

            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            if atom_index in {i, j}:
                continue

            a = np.asarray(anchors[i])
            b = np.asarray(anchors[j])

            for t in np.linspace(0, 1, 9):

                sample = a + t * (b - a)

                clearance = min(
                    clearance,
                    segment_distance(
                        sample, origin, endpoint
                    ),
                )

        score = (
            min(clearance, 40)
            + 5 * math.cos(angle - preferred)
        )

        candidates.append(
            (score, endpoint)
        )

    _, best = max(
        candidates,
        key=lambda item: item[0],
    )

    return tuple(float(v) for v in best)


def build_route(
    anchor,
    escape,
    endpoint,
    side,
    lane,
):

    ax, ay = anchor
    ex, ey = escape
    px, py = endpoint

    lane_x = (
        375 + lane * 12
        if side == "left"
        else 1425 - lane * 12
    )

    return [
        (ax, ay),
        (ex, ey),
        (lane_x, ey),
        (lane_x, py),
        (px, py),
    ]


def draw_route(parent, row, points):

    color, _ = interaction_style(row)

    path = "M " + " L ".join(
        f"{x:.3f},{y:.3f}"
        for x, y in points
    )

    element(
        parent,
        "path",
        d=path,
        fill="none",
        stroke=color,
        stroke_width=2.6,
        stroke_dasharray="9 6",
        stroke_linejoin="round",
        opacity=0.90,
        data_interaction_id=row["interaction_id"],
        data_ligand_index=row["ligand_index"],
    )


def build_vector_circuit(
    mol,
    report,
    identifier,
    atom_indices=False,
):

    root = ET.Element(
        tag("svg"),
        {
            "width": str(WIDTH),
            "height": str(HEIGHT),
            "viewBox": f"0 0 {WIDTH} {HEIGHT}",
            "version": "1.1",
        },
    )

    element(
        root,
        "rect",
        x=0,
        y=0,
        width=WIDTH,
        height=HEIGHT,
        fill="#FFFFFF",
    )

    text(
        root, 45, 60,
        "MolArch MIC V3 Vector",
        size=40,
        weight="bold",
    )

    text(
        root, 45, 92,
        f"Molecular Interaction Circuit | {identifier}",
        size=22,
        color=MUTED,
    )

    ligand_svg, local_anchors = native_ligand_svg(
        mol,
        atom_indices=atom_indices,
    )

    offset_x = 380
    offset_y = 330

    anchors = {
        i: (x + offset_x, y + offset_y)
        for i, (x, y) in local_anchors.items()
    }

    rows = report["interactions"]

    ids = [
        row["interaction_id"]
        for row in rows
    ]

    require(
        len(ids) == len(set(ids)),
        "Duplicate interaction IDs",
    )

    groups = group_interactions(rows)

    cards = build_cards(groups, anchors)

    validate_cards(cards)

    text(
        root, WIDTH / 2, 180,
        "Ligand molecular structure",
        size=26,
        weight="bold",
        anchor="middle",
    )

    text(
        root, WIDTH / 2, 212,
        report["depiction"]["signature"]["formula"],
        size=22,
        color=MUTED,
        anchor="middle",
    )

    route_layer = element(
        root, "g", id="interaction-routes"
    )

    ligand_layer = element(
        root,
        "g",
        id="native-ligand",
        transform=(
            f"translate({offset_x},{offset_y})"
        ),
    )

    for child in ligand_svg:

        ligand_layer.append(deepcopy(child))

    card_layer = element(
        root, "g", id="residue-terminals"
    )

    marker_layer = element(
        root, "g", id="atom-terminals"
    )

    connections = []

    lane_counts = Counter()

    terminal_rows = defaultdict(list)

    for card in cards:

        ports = draw_card(card_layer, card)

        for row in card["rows"]:

            index = int(row["ligand_index"])

            require(
                index in anchors,
                "Unknown ligand atom index",
            )

            require(
                mol.GetAtomWithIdx(index).GetSymbol()
                == row["ligand_element"],
                "Ligand element mismatch",
            )

            anchor = anchors[index]

            escape = choose_escape(
                anchor,
                index,
                anchors,
                mol,
                card["side"],
            )

            lane = lane_counts[card["side"]]

            lane_counts[card["side"]] += 1

            endpoint = ports[row["interaction_id"]]

            route = build_route(
                anchor,
                escape,
                endpoint,
                card["side"],
                lane,
            )

            draw_route(
                route_layer,
                row,
                route,
            )

            terminal_rows[index].append(row)

            connections.append({
                "interaction_id": row["interaction_id"],
                "ligand_index": index,
                "protein_residue": row["protein_residue"],
                "drawing_anchor": list(anchor),
                "card_endpoint": list(endpoint),
                "route": [
                    list(point)
                    for point in route
                ],
            })

    # Draw one terminal per unique ligand atom.
    # Shared atoms retain all interaction IDs.

    for index, attached in terminal_rows.items():

        x, y = anchors[index]

        colors = [
            interaction_style(row)[0]
            for row in attached
        ]

        marker = element(
            marker_layer,
            "g",
            data_ligand_index=index,
            data_interaction_ids=" ".join(
                row["interaction_id"]
                for row in attached
            ),
        )

        element(
            marker,
            "circle",
            cx=x,
            cy=y,
            r=8,
            fill="none",
            stroke=colors[0],
            stroke_width=2.5,
        )

        if len(attached) > 1:

            element(
                marker,
                "circle",
                cx=x,
                cy=y,
                r=12,
                fill="none",
                stroke=colors[1],
                stroke_width=1.8,
                stroke_dasharray="4 3",
            )

    # Dynamic legend: only categories present.

    legend = {}

    for row in rows:

        color, label = interaction_style(row)

        legend[label] = color

    for i, (label, color) in enumerate(
        legend.items()
    ):

        x = 380 + (i % 2) * 530
        y = 1130 + (i // 2) * 32

        element(
            root,
            "line",
            x1=x,
            y1=y,
            x2=x + 45,
            y2=y,
            stroke=color,
            stroke_width=3,
            stroke_dasharray="9 6",
        )

        text(
            root, x + 58, y + 6,
            label,
            size=18,
        )

    warnings = sum(
        row["interaction_type"] == "geometric_overlap"
        for row in rows
    )

    text(
        root, WIDTH / 2, 1220,
        (
            f"Atoms: {mol.GetNumAtoms()}  |  "
            f"Bonds: {mol.GetNumBonds()}  |  "
            f"Residues: {len(groups)}  |  "
            f"Candidates: {len(rows) - warnings}  |  "
            f"Warnings: {warnings}"
        ),
        size=20,
        anchor="middle",
    )

    text(
        root, WIDTH / 2, 1270,
        "Distances originate from the docked 3D pose.",
        size=18,
        color=MUTED,
        anchor="middle",
    )

    text(
        root, WIDTH / 2, 1302,
        (
            "Schematic routes; computational candidates. "
            "Protonation and topology require validation."
        ),
        size=17,
        color=MUTED,
        anchor="middle",
    )

    require(
        len(connections) == len(rows),
        "Missing rendered interaction records",
    )

    require(
        not list(root.iter(tag("image"))),
        "Raster image detected in vector document",
    )

    svg_bytes = ET.tostring(
        root,
        encoding="utf-8",
        xml_declaration=True,
    )

    layout = {
        "status": "PASS_MIC_V3_VECTOR_LAYOUT",
        "canvas": [WIDTH, HEIGHT],
        "native_vector": True,
        "embedded_raster_images": 0,
        "residue_cards": len(cards),
        "interaction_records": len(rows),
        "rendered_connections": len(connections),
        "unique_atom_terminals": len(terminal_rows),
        "shared_atom_terminals": sum(
            len(v) > 1
            for v in terminal_rows.values()
        ),
        "drawing_anchor_count": len(anchors),
        "card_collision_check": True,
        "routing_method": "local_clearance_orthogonal",
        "global_crossing_free_verified": False,
        "visual_acceptance": False,
        "connections": connections,
        "publication_ready": False,
    }

    return svg_bytes, layout
