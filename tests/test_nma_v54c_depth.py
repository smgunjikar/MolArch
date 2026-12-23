
import numpy as np
import pyvista as pv

from molarch.visualization.nma_v4.depth_exposure import (
    identify_depth_obstructions,
    depth_surface_exposure,
    ExposureConfig,
)


def test_deeper_network_obstruction():

    surface = np.array([
        [0, 0, 2],
    ])

    network = np.array([
        [0, 0, 4],
        [0, 0, 0],
    ])

    mask = identify_depth_obstructions(
        surface,
        network,
        radius_A=1.0,
    )

    assert mask[0]


def test_rear_surface_retained():

    surface = np.array([
        [0, 0, -5],
    ])

    network = np.array([
        [0, 0, 0],
        [0, 0, 3],
    ])

    mask = identify_depth_obstructions(
        surface,
        network,
        radius_A=1.0,
    )

    assert not mask[0]


def test_radius_monotonicity():

    surface = np.array([
        [0, 0, 2],
        [1, 0, 2],
        [2, 0, 2],
        [4, 0, 2],
    ])

    network = np.array([
        [0, 0, 0],
        [0, 0, 4],
    ])

    small = identify_depth_obstructions(
        surface,
        network,
        radius_A=0.5,
    )

    large = identify_depth_obstructions(
        surface,
        network,
        radius_A=2.5,
    )

    assert np.all(
        ~small | large
    )


def test_distant_surface():

    surface = np.array([
        [10, 10, 5],
    ])

    network = np.array([
        [0, 0, 0],
    ])

    mask = identify_depth_obstructions(
        surface,
        network,
        radius_A=1,
    )

    assert not mask[0]


def test_surface_partition():

    mesh = pv.Sphere(
        radius=5.0,
        theta_resolution=100,
        phi_resolution=100,
    )

    xyz = np.array([
        [-1, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
    ], dtype=float)

    before = xyz.copy()

    retained, removed, report = (
        depth_surface_exposure(
            mesh,
            xyz,
            [0, 0, 20],
            [0, 0, 0],
            [0, 1, 0],
        )
    )

    assert removed is not None

    assert report[
        "removed_cells"
    ] > 0

    assert report[
        "area_conservation_error_A2"
    ] < 1e-4

    assert (
        retained.n_cells
        + removed.n_cells
        == mesh.n_cells
    )

    assert np.array_equal(
        before,
        xyz,
    )


def test_retained_surface_threshold():

    mesh = pv.Sphere(
        radius=5,
        theta_resolution=100,
        phi_resolution=100,
    )

    network = np.array([
        [0, 0, 0],
    ])

    _, _, report = depth_surface_exposure(

        mesh,

        network,

        [0, 0, 20],

        [0, 0, 0],

        [0, 1, 0],

        config=ExposureConfig(

            radius_A=2.5,

            minimum_retained_fraction=0.80,

            max_iterations=8,

        ),

    )

    assert report[
        "retained_fraction"
    ] >= 0.80


def test_rgb_preservation():

    mesh = pv.Sphere(
        radius=5,
    )

    mesh.point_data["SurfaceRGB"] = np.tile(

        [35, 180, 76],

        (mesh.n_points, 1),

    ).astype(np.uint8)

    retained, removed, report = (
        depth_surface_exposure(

            mesh,

            [[0, 0, 0]],

            [0, 0, 20],

            [0, 0, 0],

            [0, 1, 0],

        )
    )

    assert "SurfaceRGB" in retained.point_data

    assert np.all(

        retained.point_data["SurfaceRGB"]

        == [35, 180, 76]

    )
