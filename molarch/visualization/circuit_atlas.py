"""
MolArch MIC V3 Spatial Interaction Atlas.

Deterministic scientific figure composition.
Molecular coordinates remain unchanged.
"""

import os
from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw, ImageFont
from molarch.visualization.geometry_inset import reconstruct_geometry, dashed_line


INK = "#253746"
MUTED = "#60788E"
BORDER = "#D5DFE6"
PANEL = "#F3F6F8"

COLORS = {
    "HBAcceptor": "#32965D",
    "HBDonor": "#32965D",
    "Hydrophobic": "#D39B32",
    "VdWContact": "#8197A8",
    "large_overlap": "#D94848",
    "warning": "#E88B32",
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_font(size, bold=False):

    windows = Path(
        os.environ.get("WINDIR", r"C:\Windows")
    )

    candidates = [
        windows / "Fonts" / (
            "arialbd.ttf" if bold else "arial.ttf"
        ),
        Path(
            "DejaVuSans-Bold.ttf"
            if bold else "DejaVuSans.ttf"
        ),
    ]

    for path in candidates:

        try:
            return ImageFont.truetype(
                str(path),
                size=size,
            )

        except OSError:
            continue

    raise RuntimeError(
        "No supported TrueType font found"
    )


def interaction_style(row):

    kind = row["interaction_type"]

    if kind == "geometric_overlap":

        if row.get("severity") == "large_overlap":

            return (
                "Large overlap warning",
                COLORS["large_overlap"],
            )

        return (
            "Overlap warning",
            COLORS["warning"],
        )

    if kind in {"HBAcceptor", "HBDonor"}:

        return (
            "H-bond candidate",
            COLORS[kind],
        )

    if kind == "Hydrophobic":

        return (
            "Hydrophobic candidate",
            COLORS[kind],
        )

    if kind == "VdWContact":

        return (
            "Van der Waals candidate",
            COLORS[kind],
        )

    raise RuntimeError(
        f"Unsupported interaction type: {kind}"
    )


def build_register(records):

    register = []
    seen = set()

    for row in records:

        identifier = row["interaction_id"]

        require(
            identifier not in seen,
            f"Duplicate interaction: {identifier}",
        )

        seen.add(identifier)

        label, color = interaction_style(row)

        distance = float(row["distance_A"])

        require(
            np.isfinite(distance) and distance > 0,
            "Invalid interaction distance",
        )

        detail = f"D: {distance:.2f} Å"

        if row["interaction_type"] == "geometric_overlap":

            detail += (
                f" | Overlap: {row['overlap_A']:.2f} Å"
            )

        elif row.get("hydrogen_geometry_verified"):

            geometry = row["hydrogen_geometry"]

            detail += (
                f" | Angle: "
                f"{geometry['DHA_angle_deg']:.1f}°"
            )

        register.append({
            "interaction_id": identifier,
            "number": len(register) + 1,
            "residue": row["protein_residue"],
            "protein_atom": row["protein_atom"],
            "ligand_atom": (
                f"{row['ligand_element']}"
                f"[{row['ligand_index']}]"
            ),
            "label": label,
            "color": color,
            "detail": detail,
        })

    return register


def fit_image(pixels, width, height):

    image = Image.fromarray(
        np.asarray(pixels, dtype=np.uint8)
    ).convert("RGB")

    image.thumbnail(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    return image


def draw_projected_labels(draw, annotations, box, font, scale):
    """Place nonoverlapping labels in image space with leader lines."""
    x1, y1, x2, y2 = box
    occupied = []
    placements = []
    pad = max(3, round(4 * scale))
    for item in annotations:
        u, v = item["uv"]
        require(0 <= u <= 1 and 0 <= v <= 1,
                f"Anchor outside viewport: {item['label']}")
        x, y = x1 + u * (x2-x1), y1 + v * (y2-y1)
        label = item["label"]
        b = draw.textbbox((0, 0), label, font=font)
        w, h = b[2]-b[0]+2*pad, b[3]-b[1]+2*pad
        chosen = None
        for radius in range(18, 321, 12):
            for angle in np.linspace(0, 2*np.pi, 24, endpoint=False):
                cx = x + radius*scale*np.cos(angle)
                cy = y + radius*scale*np.sin(angle)
                rect = (round(cx-w/2), round(cy-h/2), round(cx+w/2), round(cy+h/2))
                if not (x1 <= rect[0] and y1 <= rect[1] and rect[2] <= x2 and rect[3] <= y2):
                    continue
                if any(not (rect[2]+pad < q[0] or rect[0]-pad > q[2] or rect[3]+pad < q[1] or rect[1]-pad > q[3]) for q in occupied):
                    continue
                chosen = rect
                break
            if chosen is not None:
                break
        require(chosen is not None, f"No label placement: {label}")
        occupied.append(chosen)
        placements.append((item, (x,y), chosen, b))
    for item, anchor, rect, b in placements:
        target = (min(max(anchor[0],rect[0]),rect[2]), min(max(anchor[1],rect[1]),rect[3]))
        draw.line([anchor,target], fill=item["color"], width=max(1,round(scale)))
    for item, anchor, rect, b in placements:
        draw.rounded_rectangle(rect, radius=pad, fill="white", outline=item["color"], width=max(1,round(scale)))
        draw.text((rect[0]+pad-b[0],rect[1]+pad-b[1]),item["label"],font=font,fill=INK)
    return [{"label": item["label"], "bounds": list(rect), "anchor": list(anchor)} for item,anchor,rect,b in placements]


def draw_large_geometry(draw, geometry, box, font):
    result = reconstruct_geometry(geometry)
    coords = np.vstack([result[k] for k in ("donor", "hydrogen", "acceptor")])
    x1,y1,x2,y2 = box
    span = np.ptp(coords,axis=0)
    scale = min((x2-x1)*.78/max(span[0],.01),(y2-y1)*.45/max(span[1],.01))
    pts = (coords-(coords.min(axis=0)+coords.max(axis=0))/2)*scale + [(x1+x2)/2,(y1+y2)/2]
    d,h,a = pts
    radius = max(5,round((y2-y1)*.065))
    draw.line([tuple(d),tuple(h)],fill="#8197A8",width=max(2,radius//2))
    dashed_line(draw,h,a,"#32965D",max(2,radius//2),dash=radius,gap=max(2,radius//2))
    for p,c,label in zip(pts,["#8197A8","#EEEEEE","#8197A8"],["D","H","A"]):
        x,y=p
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=c,outline=INK)
        draw.text((x,y+radius+2),label,font=font,fill=INK,anchor="mt")
    draw.text(((x1+x2)/2,y1+2),f"D-H-A: {result['angle_deg']:.1f}°",font=font,fill=INK,anchor="mt")
    return {"status":"PASS_GEOMETRY_INSET","representation":"Proportional planar reconstruction","distance_error_A":result["distance_error_A"],"angle_deg":result["angle_deg"],"original_coordinates_modified":False}


def compose_atlas(
    molecular_pixels,
    records,
    identifier,
    size=(1600, 1200),
    annotations=None,
):

    width, height = size

    require(
        width >= 1600 and height >= 1200,
        "Atlas canvas is too small",
    )

    scale = width / 1600

    def S(value):
        return round(value * scale)

    canvas = Image.new(
        "RGB",
        size,
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    fonts = {
        "title": load_font(S(35), True),
        "heading": load_font(S(21), True),
        "bold": load_font(S(17), True),
        "body": load_font(S(16)),
        "small": load_font(S(14)),
        "tiny": load_font(S(12)),
    }

    text_bounds = []

    def text(x, y, value, font="body", color=INK):

        x, y = S(x), S(y)

        bounds = draw.textbbox(
            (x, y),
            value,
            font=fonts[font],
        )

        require(
            bounds[0] >= 0
            and bounds[1] >= 0
            and bounds[2] <= width
            and bounds[3] <= height,
            f"Text exceeds canvas: {value}",
        )

        draw.text(
            (x, y),
            value,
            font=fonts[font],
            fill=color,
        )

        text_bounds.append(list(bounds))

    def panel(x1, y1, x2, y2, fill="white"):

        draw.rounded_rectangle(
            tuple(map(S, (x1, y1, x2, y2))),
            radius=S(10),
            fill=fill,
            outline=BORDER,
            width=max(1, S(1)),
        )

    register = build_register(records)

    require(
        len(register) <= 8,
        "Atlas supports up to eight records per page; "
        "pagination is required for larger registers",
    )

    # Header

    text(
        35, 25,
        "MolArch MIC V3 3D Atlas",
        "title",
    )

    text(
        35, 72,
        f"Spatial molecular interaction geometry | {identifier}",
        "body",
        MUTED,
    )

    # Panel A: molecular scene

    panel(35, 120, 1015, 870)

    text(
        55, 138,
        "A  Spatial interaction architecture",
        "heading",
    )

    molecule = fit_image(
        molecular_pixels,
        S(940),
        S(670),
    )

    x = S(55) + (S(940) - molecule.width) // 2
    y = S(180) + (S(670) - molecule.height) // 2

    canvas.paste(molecule, (x, y))
    placements = draw_projected_labels(draw, annotations or [], (x,y,x+molecule.width-1,y+molecule.height-1), fonts["small"], scale)

    # Panel B: interaction register

    panel(1035, 120, 1565, 870)

    text(
        1055, 138,
        "B  Interaction register",
        "heading",
    )

    for i, row in enumerate(register):

        y = 185 + i * 82

        draw.rounded_rectangle(
            (
                S(1053),
                S(y),
                S(1547),
                S(y + 73),
            ),
            radius=S(6),
            fill=PANEL,
        )

        draw.rectangle(
            (
                S(1053),
                S(y + 8),
                S(1057),
                S(y + 65),
            ),
            fill=row["color"],
        )

        text(
            1068, y + 5,
            f"{row['number']:02d} | {row['residue']} {row['protein_atom']}"
            f" | {row['ligand_atom']}",
            "bold",
        )

        text(
            1068, y + 27,
            f"{row['interaction_id']} | {row['label']}",
            "small",
            row["color"],
        )

        text(
            1068, y + 48,
            row["detail"],
            "small",
        )

    # Panel C: explicit hydrogen geometry

    panel(35, 890, 1015, 1090, PANEL)

    text(
        55, 908,
        "C  Explicit hydrogen-bond geometry",
        "heading",
    )

    hydrogen_rows = [
        row for row in records
        if row.get("hydrogen_geometry_verified")
    ]

    require(
        len(hydrogen_rows) <= 2,
        "Hydrogen geometry panel requires pagination",
    )

    if not hydrogen_rows:

        text(
            55, 955,
            "No verified explicit hydrogen geometry in this selection.",
            "body",
            MUTED,
        )

    inset_reports = []

    for i, row in enumerate(hydrogen_rows):

        geometry = row["hydrogen_geometry"]

        y = 950 + i * 62

        text(
            55, y,
            f"{row['protein_residue']} "
            f"{row['protein_atom']} | "
            f"{row['hydrogen_name']} | "
            f"Ligand {row['ligand_element']}"
            f"[{row['ligand_index']}]",
            "bold",
        )

        if len(hydrogen_rows) == 1:
            text(55, y + 26, f"D–A: {geometry['donor_acceptor_distance_A']:.2f} Å    D–H: {geometry['donor_hydrogen_distance_A']:.2f} Å", "body")
            text(55, y + 52, f"H···A: {geometry['hydrogen_acceptor_distance_A']:.2f} Å    Angle: {geometry['DHA_angle_deg']:.1f}°", "body")
        else:
            text(
                55, y + 26,
                f"D–A: {geometry['donor_acceptor_distance_A']:.2f} Å"
                f"    D–H: {geometry['donor_hydrogen_distance_A']:.2f} Å"
                f"    H···A: {geometry['hydrogen_acceptor_distance_A']:.2f} Å"
                f"    Angle: {geometry['DHA_angle_deg']:.1f}°",
                "body",
            )

    if len(hydrogen_rows) == 1:
        inset_reports.append(draw_large_geometry(
            draw, hydrogen_rows[0]["hydrogen_geometry"],
            box=(S(520), S(930), S(995), S(1080)),
            font=fonts["small"],
        ))

    # Panel D: element legend

    panel(1035, 890, 1565, 1090)

    text(
        1055, 908,
        "D  Molecular color key",
        "heading",
    )

    legend = [
        ("Ligand carbon", "#C89B3C"),
        ("Protein carbon", "#8197A8"),
        ("Oxygen", "#D63D45"),
        ("Nitrogen", "#3268BA"),
        ("Hydrogen", "#EEEEEE"),
    ]

    for i, (label, color) in enumerate(legend):

        y = 947 + i * 25

        draw.ellipse(
            (
                S(1057), S(y),
                S(1073), S(y + 16),
            ),
            fill=color,
            outline=MUTED,
            width=max(1, S(1)),
        )

        text(
            1084, y - 1,
            label,
            "small",
        )

    candidates = sum(
        row["interaction_type"] != "geometric_overlap"
        for row in records
    )

    warnings = len(records) - candidates

    text(
        35, 1110,
        f"Records: {len(records)} | "
        f"Candidates: {candidates} | "
        f"Overlap warnings: {warnings}",
        "bold",
    )

    text(
        35, 1142,
        "Distances and angles originate from prepared docked coordinates.",
        "small",
        MUTED,
    )

    text(
        35, 1165,
        "Computational candidates. Protonation and topology require independent validation.",
        "small",
        MUTED,
    )

    return np.asarray(canvas).copy(), {
        "status": "PASS_MIC_ATLAS_COMPOSITION",
        "dimensions": [width, height],
        "register": register,
        "register_count": len(register),
        "hydrogen_geometry_count": len(hydrogen_rows),
        "geometry_insets": inset_reports,
        "annotation_placements": placements,
        "annotation_count": len(placements),
        "candidate_count": candidates,
        "warning_count": warnings,
        "text_bounds_checked": len(text_bounds),
        "publication_ready": False,
    }
