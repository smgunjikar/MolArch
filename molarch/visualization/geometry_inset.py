"""
MolArch MIC V3 hydrogen geometry inset.

Reconstructs a proportional planar representation
from verified distances and D-H-A angle.

Does not modify molecular coordinates.
"""

import math

import numpy as np


def reconstruct_geometry(geometry, tolerance=0.02):

    dh = float(
        geometry["donor_hydrogen_distance_A"]
    )

    ha = float(
        geometry["hydrogen_acceptor_distance_A"]
    )

    da = float(
        geometry["donor_acceptor_distance_A"]
    )

    angle = float(
        geometry["DHA_angle_deg"]
    )

    values = np.array([dh, ha, da, angle])

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite geometry")

    if min(dh, ha, da) <= 0:
        raise ValueError("Invalid distance")

    if not 0 < angle <= 180:
        raise ValueError("Invalid angle")

    theta = math.radians(180 - angle)

    donor = np.array([-dh, 0.0])
    hydrogen = np.array([0.0, 0.0])

    acceptor = np.array([
        ha * math.cos(theta),
        -ha * math.sin(theta),
    ])

    reconstructed_da = float(
        np.linalg.norm(donor - acceptor)
    )

    error = abs(reconstructed_da - da)

    if error > tolerance:
        raise ValueError(
            f"Inconsistent geometry: {error:.4f} A"
        )

    return {
        "donor": donor,
        "hydrogen": hydrogen,
        "acceptor": acceptor,
        "DH_A": dh,
        "HA_A": ha,
        "DA_A": da,
        "angle_deg": angle,
        "reconstructed_DA_A": reconstructed_da,
        "distance_error_A": error,
    }


def dashed_line(
    draw,
    start,
    end,
    color,
    width,
    dash=9,
    gap=6,
):

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    vector = end - start
    length = np.linalg.norm(vector)

    if length <= 0:
        return

    direction = vector / length
    position = 0.0

    while position < length:

        a = start + position * direction

        b = start + min(
            position + dash,
            length,
        ) * direction

        draw.line(
            [tuple(a), tuple(b)],
            fill=color,
            width=width,
        )

        position += dash + gap


def draw_geometry_inset(
    draw,
    geometry,
    box,
    font,
):

    result = reconstruct_geometry(geometry)

    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    if width <= 0 or height <= 0:
        raise ValueError("Invalid inset bounds")

    coords = np.vstack([
        result["donor"],
        result["hydrogen"],
        result["acceptor"],
    ])

    minimum = coords.min(axis=0)
    maximum = coords.max(axis=0)

    span = maximum - minimum

    scale = min(
        width * 0.72 / max(span[0], 0.01),
        height * 0.35 / max(span[1], 0.01),
    )

    center = (minimum + maximum) / 2

    points = (
        (coords - center) * scale
        + np.array([
            (x1 + x2) / 2,
            y1 + height * 0.50,
        ])
    )

    donor, hydrogen, acceptor = points

    line_width = max(2, round(height * 0.025))

    radius = max(5, round(height * 0.075))

    draw.line(
        [tuple(donor), tuple(hydrogen)],
        fill="#8197A8",
        width=line_width,
    )

    dashed_line(
        draw,
        hydrogen,
        acceptor,
        color="#32965D",
        width=line_width,
        dash=max(3, radius),
        gap=max(2, radius // 2),
    )

    for point, color, label in [
        (donor, "#3268BA", "D"),
        (hydrogen, "#EEEEEE", "H"),
        (acceptor, "#D63D45", "A"),
    ]:

        x, y = point

        draw.ellipse(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius,
            ),
            fill=color,
            outline="#60788E",
            width=max(1, line_width // 2),
        )

        draw.text(
            (x, y + radius * 1.8),
            label,
            font=font,
            fill="#253746",
            anchor="mt",
        )

    draw.text(
        (
            (x1 + x2) / 2,
            y1 + height * 0.04,
        ),
        f"D-H-A: {result['angle_deg']:.1f}°",
        font=font,
        fill="#253746",
        anchor="mt",
    )

    return {
        "status": "PASS_GEOMETRY_INSET",
        "representation": "Proportional planar reconstruction",
        "distance_error_A": result["distance_error_A"],
        "angle_deg": result["angle_deg"],
        "original_coordinates_modified": False,
    }
