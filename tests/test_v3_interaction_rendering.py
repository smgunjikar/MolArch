
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from molarch.visualization.interaction_rendering import (
    dashed_segments,
    dashed_tube,
    label_position,
    interaction_label,
    choose_records,
    record_style,
)


def test_dashed_segments():

    segments = dashed_segments(
        [0, 0, 0],
        [3, 0, 0]
    )

    assert len(segments) > 0

    assert np.allclose(
        segments[0][0],
        [0, 0, 0]
    )


def test_dash_lengths():

    segments = dashed_segments(
        [0, 0, 0],
        [3, 0, 0],
        dash_length=0.2,
        gap_length=0.1
    )

    for first, second in segments:

        assert np.linalg.norm(
            second - first
        ) <= 0.200001


def test_segments_do_not_overshoot():

    segments = dashed_segments(
        [0, 0, 0],
        [1.05, 0, 0]
    )

    for first, second in segments:

        assert first[0] >= 0

        assert second[0] <= 1.050001


def test_zero_length_rejected():

    with pytest.raises(ValueError):

        dashed_segments(
            [1, 1, 1],
            [1, 1, 1]
        )


def test_invalid_dash_rejected():

    with pytest.raises(ValueError):

        dashed_segments(
            [0, 0, 0],
            [1, 0, 0],
            dash_length=0
        )


def test_negative_gap_rejected():

    with pytest.raises(ValueError):

        dashed_segments(
            [0, 0, 0],
            [1, 0, 0],
            gap_length=-1
        )


def test_nonfinite_coordinates():

    with pytest.raises(ValueError):

        dashed_segments(
            [float("nan"), 0, 0],
            [1, 0, 0]
        )


def test_tube_geometry():

    mesh = dashed_tube(
        [0, 0, 0],
        [3, 0, 0]
    )

    assert mesh.n_points > 0

    assert mesh.n_cells > 0

    assert np.isfinite(
        mesh.points
    ).all()


def test_label_position():

    point = label_position(
        [0, 0, 0],
        [2, 0, 0],
        offset=0.35
    )

    assert point[0] == pytest.approx(1)

    assert np.linalg.norm(
        point - np.array([1, 0, 0])
    ) == pytest.approx(0.35)


def test_hydrogen_bond_label():

    label = interaction_label({
        "interaction_type": "HBAcceptor",
        "distance_A": 3.31,
        "DHA_angle_deg": 167.62,
    })

    assert "3.31" in label

    assert "167.6" in label


def test_overlap_label():

    label = interaction_label({
        "interaction_type": "geometric_overlap",
        "distance_A": 2.68,
        "overlap_A": 0.72,
    })

    assert "2.68" in label

    assert "0.72" in label


def test_warning_color():

    style = record_style({
        "interaction_type": "geometric_overlap",
        "severity": "warning",
    })

    assert style["color"] == "#E88B32"


def test_large_overlap_color():

    style = record_style({
        "interaction_type": "geometric_overlap",
        "severity": "large_overlap",
    })

    assert style["color"] == "#D94848"


def test_unknown_mode():

    with pytest.raises(ValueError):

        choose_records(
            {},
            mode="invalid"
        )
