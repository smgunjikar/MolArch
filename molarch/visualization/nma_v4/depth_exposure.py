
"""
MolArch NMA V5.4C

Depth-aware surface exposure.

All operations affect visualization meshes only.
Original molecular coordinates remain unchanged.
"""

import numpy as np

from scipy.spatial import cKDTree

from molarch.visualization.nma_v4.adaptive_exposure import (
    ExposureConfig,
    validate_coordinates,
    camera_basis,
    project_coordinates,
    split_mesh,
    sample_segments,
)


def identify_depth_obstructions(
    projected_surface,
    projected_network,
    radius_A,
    depth_margin_A=0.10,
):

    surface = validate_coordinates(
        projected_surface
    )

    network = validate_coordinates(
        projected_network
    )

    if radius_A <= 0:

        raise ValueError(
            "Radius must be positive"
        )

    if depth_margin_A < 0:

        raise ValueError(
            "Depth margin must be nonnegative"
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

    for i, neighbors in enumerate(
        neighborhoods
    ):

        if not neighbors:
            continue

        depths = network[
            neighbors,
            2,
        ]

        # Compare against the deepest
        # relevant network sample.
        #
        # Larger projected depth means
        # closer to the camera.

        deepest_network_depth = np.min(
            depths
        )

        obstructing[i] = (

            surface[i, 2]

            > deepest_network_depth

            + depth_margin_A

        )

    return obstructing


def depth_surface_exposure(
    mesh,
    network_xyz,
    camera_position,
    focal_point,
    view_up,
    config=None,
):

    if config is None:

        config = ExposureConfig(
            radius_A=1.35,
            depth_margin_A=0.10,
            minimum_retained_fraction=0.45,
            max_iterations=8,
        )

    if not (
        0 < config.minimum_retained_fraction <= 1
    ):

        raise ValueError(
            "Invalid minimum retained fraction"
        )

    if config.max_iterations < 1:

        raise ValueError(
            "Invalid iteration count"
        )

    network = validate_coordinates(
        network_xyz
    )

    original_coordinates = network.copy()

    surface = mesh.triangulate()

    if (
        surface.n_cells == 0
        or surface.area <= 0
    ):

        raise RuntimeError(
            "Invalid surface mesh"
        )

    basis = camera_basis(
        camera_position,
        focal_point,
        view_up,
    )

    projected_network = project_coordinates(
        network,
        focal_point,
        basis,
    )

    projected_surface = project_coordinates(
        surface.cell_centers().points,
        focal_point,
        basis,
    )

    original_area = float(
        surface.area
    )

    radius = float(
        config.radius_A
    )

    attempts = []

    accepted = None

    for iteration in range(
        config.max_iterations
    ):

        mask = identify_depth_obstructions(
            projected_surface,
            projected_network,
            radius_A=radius,
            depth_margin_A=config.depth_margin_A,
        )

        if mask.all():

            radius *= 0.8

            continue

        retained, removed = split_mesh(
            surface,
            mask,
        )

        retained_area = float(
            retained.area
        )

        removed_area = (
            float(removed.area)
            if removed is not None
            else 0.0
        )

        fraction = (
            retained_area / original_area
        )

        attempts.append({

            "iteration": iteration + 1,

            "radius_A": radius,

            "retained_fraction": fraction,

            "removed_cells": int(mask.sum()),

        })

        if (
            fraction
            >= config.minimum_retained_fraction
        ):

            accepted = (
                retained,
                removed,
                mask,
                retained_area,
                removed_area,
                fraction,
            )

            break

        radius *= 0.8

    if accepted is None:

        raise RuntimeError(
            "No acceptable surface exposure found"
        )

    (
        retained,
        removed,
        mask,
        retained_area,
        removed_area,
        fraction,
    ) = accepted

    area_error = abs(
        original_area
        - retained_area
        - removed_area
    )

    if area_error > max(
        1e-5,
        original_area * 1e-6,
    ):

        raise RuntimeError(
            "Surface area conservation failed"
        )

    if not np.array_equal(
        network,
        original_coordinates,
    ):

        raise RuntimeError(
            "Molecular coordinates were modified"
        )

    report = {

        "status":
            "PASS_DEPTH_SURFACE_EXPOSURE",

        "algorithm":
            "NMA_V54C_DEPTH_MINIMUM",

        "original_cells":
            int(surface.n_cells),

        "retained_cells":
            int(retained.n_cells),

        "removed_cells":
            int(mask.sum()),

        "original_area_A2":
            original_area,

        "retained_area_A2":
            retained_area,

        "removed_area_A2":
            removed_area,

        "area_conservation_error_A2":
            area_error,

        "retained_fraction":
            fraction,

        "retained_percent":
            fraction * 100.0,

        "effective_radius_A":
            radius,

        "depth_margin_A":
            config.depth_margin_A,

        "network_samples":
            int(len(network)),

        "coordinates_modified":
            False,

        "visualization_operation":
            True,

        "biological_cavity_detection":
            False,

        "attempts":
            attempts,

        "publication_ready":
            False,

    }

    return retained, removed, report
