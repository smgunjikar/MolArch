
"""
MolArch NMA V5.4B

Camera-aware molecular surface exposure.

This module modifies visualization meshes only.

It does not:
- modify atomic coordinates
- identify biological cavities
- calculate binding energy
- alter molecular connectivity
"""

from dataclasses import dataclass

import numpy as np

from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ExposureConfig:

    radius_A: float = 1.35

    depth_margin_A: float = 0.20

    minimum_retained_fraction: float = 0.40

    max_iterations: int = 5


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def normalize(vector):

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    magnitude = np.linalg.norm(vector)

    require(
        magnitude > 1e-12,
        "Invalid zero-length camera vector",
    )

    return vector / magnitude


def validate_coordinates(points):

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    require(
        points.ndim == 2
        and points.shape[1] == 3,

        "Expected an Nx3 coordinate array",
    )

    require(
        len(points) > 0,
        "Empty coordinate array",
    )

    require(
        np.isfinite(points).all(),
        "Non-finite molecular coordinates",
    )

    return points


def camera_basis(
    position,
    focal_point,
    view_up,
):

    position = np.asarray(
        position,
        dtype=np.float64,
    )

    focal_point = np.asarray(
        focal_point,
        dtype=np.float64,
    )

    forward = normalize(
        focal_point - position
    )

    right = normalize(

        np.cross(
            forward,
            view_up,
        )

    )

    up = normalize(

        np.cross(
            right,
            forward,
        )

    )

    toward_camera = -forward

    basis = np.column_stack([

        right,
        up,
        toward_camera,

    ])

    require(
        np.allclose(
            basis.T @ basis,
            np.eye(3),
            atol=1e-8,
        ),

        "Camera basis is not orthonormal",
    )

    return basis


def project_coordinates(
    points,
    focal_point,
    basis,
):

    points = validate_coordinates(points)

    origin = np.asarray(
        focal_point,
        dtype=np.float64,
    )

    return (
        points - origin
    ) @ basis


def sample_segments(
    starts,
    ends,
    spacing_A=0.50,
):

    starts = validate_coordinates(starts)

    ends = validate_coordinates(ends)

    require(
        starts.shape == ends.shape,
        "Segment coordinate mismatch",
    )

    require(
        spacing_A > 0,
        "Invalid segment sampling interval",
    )

    samples = []

    for start, end in zip(starts, ends):

        length = np.linalg.norm(
            end - start
        )

        count = max(

            2,

            int(
                np.ceil(length / spacing_A)
            ) + 1,

        )

        fractions = np.linspace(

            0.0,
            1.0,
            count,

        )

        points = (

            start[None, :]

            + fractions[:, None]

            * (end - start)[None, :]

        )

        samples.append(points)

    return np.vstack(samples)


def identify_obstructions(
    projected_surface,
    projected_network,
    radius_A,
    depth_margin_A,
):

    surface = validate_coordinates(
        projected_surface
    )

    network = validate_coordinates(
        projected_network
    )

    require(
        radius_A > 0,
        "Exposure radius must be positive",
    )

    require(
        depth_margin_A >= 0,
        "Invalid depth margin",
    )

    tree = cKDTree(
        network[:, :2]
    )

    neighborhoods = tree.query_ball_point(

        surface[:, :2],

        r=radius_A,

    )

    obstructing = np.zeros(

        len(surface),

        dtype=bool,

    )

    for index, neighbors in enumerate(
        neighborhoods
    ):

        if not neighbors:
            continue

        depths = network[
            neighbors, 2
        ]

        nearest_camera_depth = np.max(
            depths
        )

        obstructing[index] = (

            surface[index, 2]

            > nearest_camera_depth
            + depth_margin_A

        )

    return obstructing


def split_mesh(
    mesh,
    obstructing,
):

    obstructing = np.asarray(
        obstructing,
        dtype=bool,
    )

    require(
        len(obstructing) == mesh.n_cells,
        "Surface mask length mismatch",
    )

    retained_ids = np.flatnonzero(
        ~obstructing
    )

    removed_ids = np.flatnonzero(
        obstructing
    )

    require(
        len(retained_ids) > 0,
        "Exposure removed the complete surface",
    )

    retained = (

        mesh.extract_cells(retained_ids)
        .extract_surface(
            algorithm="dataset_surface"
        )

    )

    removed = None

    if len(removed_ids):

        removed = (

            mesh.extract_cells(removed_ids)
            .extract_surface(
                algorithm="dataset_surface"
            )

        )

    return retained, removed


def adaptive_surface_exposure(
    mesh,
    network_xyz,
    camera_position,
    focal_point,
    view_up,
    config=None,
):

    if config is None:

        config = ExposureConfig()

    require(
        0.0 < config.minimum_retained_fraction <= 1.0,
        "Invalid retained surface threshold",
    )

    require(
        config.max_iterations >= 1,
        "Invalid iteration count",
    )

    network_xyz = validate_coordinates(
        network_xyz
    )

    original_coordinates = (
        network_xyz.copy()
    )

    original_mesh = mesh.triangulate()

    require(
        original_mesh.n_cells > 0,
        "Empty molecular surface",
    )

    require(
        original_mesh.area > 0,
        "Invalid molecular surface area",
    )

    basis = camera_basis(

        camera_position,

        focal_point,

        view_up,

    )

    projected_network = project_coordinates(

        network_xyz,

        focal_point,

        basis,

    )

    centers = original_mesh.cell_centers().points

    projected_surface = project_coordinates(

        centers,

        focal_point,

        basis,

    )

    original_area = float(
        original_mesh.area
    )

    radius = float(
        config.radius_A
    )

    attempts = []

    accepted = None

    for iteration in range(
        config.max_iterations
    ):

        obstructing = identify_obstructions(

            projected_surface,

            projected_network,

            radius,

            config.depth_margin_A,

        )

        if obstructing.all():

            attempts.append({

                "iteration": iteration + 1,

                "radius_A": radius,

                "retained_fraction": 0.0,

            })

            radius *= 0.8

            continue

        retained, removed = split_mesh(

            original_mesh,

            obstructing,

        )

        retained_area = float(
            retained.area
        )

        removed_area = (

            float(removed.area)

            if removed is not None

            else 0.0

        )

        retained_fraction = (
            retained_area / original_area
        )

        attempts.append({

            "iteration": iteration + 1,

            "radius_A": radius,

            "retained_fraction":
                retained_fraction,

            "removed_cells":
                int(obstructing.sum()),

        })

        if (

            retained_fraction

            >= config.minimum_retained_fraction

        ):

            accepted = (

                retained,

                removed,

                retained_area,

                removed_area,

                retained_fraction,

                obstructing,

                radius,

            )

            break

        radius *= 0.8

    require(

        accepted is not None,

        "Could not satisfy minimum surface retention",

    )

    (

        retained,

        removed,

        retained_area,

        removed_area,

        retained_fraction,

        obstructing,

        radius,

    ) = accepted

    area_error = abs(

        original_area

        - retained_area

        - removed_area

    )

    require(

        area_error

        <= max(
            1e-5,
            original_area * 1e-6,
        ),

        "Surface area conservation failed",

    )

    require(

        np.array_equal(

            original_coordinates,

            network_xyz,

        ),

        "Network coordinates were modified",

    )

    report = {

        "status":
            "PASS_ADAPTIVE_SURFACE_EXPOSURE",

        "original_cells":
            int(original_mesh.n_cells),

        "retained_cells":
            int(retained.n_cells),

        "removed_cells":
            int(obstructing.sum()),

        "original_area_A2":
            original_area,

        "retained_area_A2":
            retained_area,

        "removed_area_A2":
            removed_area,

        "area_conservation_error_A2":
            area_error,

        "retained_fraction":
            retained_fraction,

        "retained_percent":
            retained_fraction * 100.0,

        "effective_radius_A":
            radius,

        "depth_margin_A":
            config.depth_margin_A,

        "network_samples":
            int(len(network_xyz)),

        "coordinates_modified":
            False,

        "attempts":
            attempts,

        "visualization_operation":
            True,

        "biological_cavity_detection":
            False,

        "publication_ready":
            False,

    }

    return retained, removed, report
