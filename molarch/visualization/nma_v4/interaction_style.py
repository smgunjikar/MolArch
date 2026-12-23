
"""
MolArch NMA V5.3.1
Interaction rendering compatibility layer.

Separates graphical dash parameters from
the scientific interaction classification.

Does not modify molecular coordinates,
interaction classifications or source records.
"""

import math

from molarch.visualization.interaction_rendering import (
    record_style,
)


DASH_PROFILES = {

    "HBAcceptor": {
        "radius": 0.055,
        "dash_length": 0.22,
        "gap_length": 0.13,
    },

    "HBDonor": {
        "radius": 0.055,
        "dash_length": 0.22,
        "gap_length": 0.13,
    },

    "Hydrophobic": {
        "radius": 0.042,
        "dash_length": 0.16,
        "gap_length": 0.15,
    },

    "VdWContact": {
        "radius": 0.025,
        "dash_length": 0.10,
        "gap_length": 0.16,
    },

    "geometric_overlap": {
        "radius": 0.060,
        "dash_length": 0.22,
        "gap_length": 0.10,
    },

}


def normalize_style(interaction_type, raw_style):

    if interaction_type not in DASH_PROFILES:

        raise ValueError(
            "Unsupported NMA interaction type: "
            f"{interaction_type}"
        )

    if not isinstance(raw_style, dict):

        raise TypeError(
            "Interaction style must be a dictionary"
        )

    profile = DASH_PROFILES[interaction_type]

    # Preserve colors and severity-specific
    # properties supplied by the original backend.

    style = dict(raw_style)

    for key, value in profile.items():

        style.setdefault(key, value)

    if "color" not in style:

        raise KeyError(
            f"Missing interaction color: "
            f"{interaction_type}"
        )

    if not isinstance(style["color"], str):

        raise TypeError(
            "Interaction color must be a string"
        )

    if not style["color"].strip():

        raise ValueError(
            "Interaction color cannot be empty"
        )

    for key in [
        "radius",
        "dash_length",
        "gap_length",
    ]:

        value = float(style[key])

        if not math.isfinite(value):

            raise ValueError(
                f"Nonfinite rendering property: {key}"
            )

        if key == "gap_length":

            if value < 0:

                raise ValueError(
                    "Gap length cannot be negative"
                )

        elif value <= 0:

            raise ValueError(
                f"{key} must be greater than zero"
            )

        style[key] = value

    return style


def compatible_record_style(record):

    interaction_type = record["interaction_type"]

    original = record_style(record)

    return normalize_style(
        interaction_type,
        original,
    )


def validate_interaction_styles(records):

    results = []

    for record in records:

        style = compatible_record_style(record)

        results.append({

            "interaction_id":
                record["interaction_id"],

            "interaction_type":
                record["interaction_type"],

            "color":
                style["color"],

            "radius":
                style["radius"],

            "dash_length":
                style["dash_length"],

            "gap_length":
                style["gap_length"],

        })

    return {
        "status": "PASS_INTERACTION_STYLE_CONTRACT",
        "validated_records": len(results),
        "records": results,
    }
