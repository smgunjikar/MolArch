
import numpy as np

import pyvista as pv

from molarch.visualization.nma_v4.adaptive_exposure import (

    ExposureConfig,

    camera_basis,

    project_coordinates,

    identify_obstructions,

    sample_segments,

    adaptive_surface_exposure,

)


def test_camera_basis():

    basis = camera_basis(

        [0, 0, 20],

        [0, 0, 0],

        [0, 1, 0],

    )

    assert np.allclose(

        basis.T @ basis,

        np.eye(3),

    )


def test_projection_depth():

    basis = camera_basis(

        [0, 0, 20],

        [0, 0, 0],

        [0, 1, 0],

    )

    points = np.array([

        [0, 0, 5],

        [0, 0, -5],

    ])

    projected = project_coordinates(

        points,

        [0, 0, 0],

        basis,

    )

    assert projected[0, 2] > 0

    assert projected[1, 2] < 0


def test_front_surface_detected():

    surface = np.array([

        [0, 0, 3],

        [0, 0, -3],

    ])

    network = np.array([

        [0, 0, 0],

    ])

    mask = identify_obstructions(

        surface,

        network,

        radius_A=1.0,

        depth_margin_A=0.1,

    )

    assert mask.tolist() == [

        True,

        False,

    ]


def test_distant_surface_retained():

    surface = np.array([

        [8, 8, 5],

    ])

    network = np.array([

        [0, 0, 0],

    ])

    mask = identify_obstructions(

        surface,

        network,

        radius_A=1.0,

        depth_margin_A=0.1,

    )

    assert not mask[0]


def test_segment_sampling():

    result = sample_segments(

        [[0, 0, 0]],

        [[2, 0, 0]],

        spacing_A=0.5,

    )

    assert len(result) == 5

    assert np.allclose(

        result[0],

        [0, 0, 0],

    )

    assert np.allclose(

        result[-1],

        [2, 0, 0],

    )


def make_scene():

    mesh = pv.Sphere(

        radius=5.0,

        theta_resolution=100,

        phi_resolution=100,

    )

    network = np.array([

        [-1, 0, 0],

        [0, 0, 0],

        [1, 0, 0],

    ], dtype=float)

    return mesh, network


def test_surface_exposure():

    mesh, network = make_scene()

    retained, removed, report = (

        adaptive_surface_exposure(

            mesh,

            network,

            camera_position=[0, 0, 20],

            focal_point=[0, 0, 0],

            view_up=[0, 1, 0],

        )

    )

    assert removed is not None

    assert retained.n_cells < mesh.n_cells

    assert report["removed_cells"] > 0

    assert report["status"] == (

        "PASS_ADAPTIVE_SURFACE_EXPOSURE"

    )


def test_area_conservation():

    mesh, network = make_scene()

    _, _, report = (

        adaptive_surface_exposure(

            mesh,

            network,

            [0, 0, 20],

            [0, 0, 0],

            [0, 1, 0],

        )

    )

    assert report[

        "area_conservation_error_A2"

    ] < 1e-4


def test_coordinate_preservation():

    mesh, network = make_scene()

    original = network.copy()

    _, _, report = (

        adaptive_surface_exposure(

            mesh,

            network,

            [0, 0, 20],

            [0, 0, 0],

            [0, 1, 0],

        )

    )

    assert np.array_equal(

        original,

        network,

    )

    assert not report["coordinates_modified"]


def test_minimum_retention():

    mesh, network = make_scene()

    _, _, report = (

        adaptive_surface_exposure(

            mesh,

            network,

            [0, 0, 20],

            [0, 0, 0],

            [0, 1, 0],

            config=ExposureConfig(

                radius_A=2.0,

                minimum_retained_fraction=0.70,

            ),

        )

    )

    assert report["retained_fraction"] >= 0.70


def test_surface_colors_preserved():

    mesh, network = make_scene()

    mesh.point_data["RGB"] = np.tile(

        [210, 220, 230],

        (mesh.n_points, 1),

    ).astype(np.uint8)

    retained, _, _ = (

        adaptive_surface_exposure(

            mesh,

            network,

            [0, 0, 20],

            [0, 0, 0],

            [0, 1, 0],

        )

    )

    assert "RGB" in retained.point_data

    assert np.all(

        retained.point_data["RGB"]

        == [210, 220, 230]

    )


def test_reverse_camera():

    mesh, network = make_scene()

    _, removed, _ = (

        adaptive_surface_exposure(

            mesh,

            network,

            [0, 0, -20],

            [0, 0, 0],

            [0, 1, 0],

        )

    )

    assert removed is not None

    assert removed.cell_centers().points[:, 2].mean() < 0
