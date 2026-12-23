
"""
MolArch NMA V4.7

Continuous molecular surface exposure.

Surface clipping modifies only the display mesh.
Original molecular coordinates remain unchanged.

This is not a biological cavity detection algorithm.
"""

import numpy as np

from scipy.spatial import cKDTree


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def normalize(vector):

    vector = np.asarray(
        vector,
        dtype=np.float64
    )

    length = np.linalg.norm(vector)

    require(
        np.isfinite(length)
        and length > 1e-12,
        "Invalid direction vector"
    )

    return vector / length


def camera_basis(camera):

    position = np.asarray(
        camera.position,
        dtype=float
    )

    focal = np.asarray(
        camera.focal_point,
        dtype=float
    )

    forward = normalize(
        position - focal
    )

    up = normalize(
        camera.up
    )

    right = normalize(
        np.cross(up, forward)
    )

    up = normalize(
        np.cross(forward, right)
    )

    return focal, right, up, forward


def project_points(
    points,
    origin,
    right,
    up,
    forward
):

    points = np.asarray(
        points,
        dtype=float
    )

    centered = points - origin

    return np.column_stack([
        centered @ right,
        centered @ up,
        centered @ forward,
    ])


def sample_segments(
    segments,
    step=0.18
):

    require(
        step > 0,
        "Sampling step must be positive"
    )

    samples = []

    for start, end in segments:

        start = np.asarray(
            start,
            dtype=float
        )

        end = np.asarray(
            end,
            dtype=float
        )

        distance = float(
            np.linalg.norm(end - start)
        )

        count = max(
            2,
            int(np.ceil(distance / step)) + 1
        )

        samples.append(
            np.linspace(
                start,
                end,
                count
            )
        )

    if not samples:

        return np.empty(
            (0, 3),
            dtype=float
        )

    return np.vstack(samples)


def exposure_scalar(
    surface_points,
    network_points,
    camera,
    margin=0.80,
    depth_tolerance=0.20,
    neighbors=12,
):

    """
    Positive values indicate foreground regions
    eligible for display-only surface exposure.

    Negative values retain the molecular surface.
    """

    require(
        margin > 0,
        "Exposure margin must be positive"
    )

    origin, right, up, forward = (
        camera_basis(camera)
    )

    surface_projected = project_points(
        surface_points,
        origin,
        right,
        up,
        forward
    )

    network_projected = project_points(
        network_points,
        origin,
        right,
        up,
        forward
    )

    require(
        len(network_projected) > 0,
        "Empty molecular exposure network"
    )

    tree = cKDTree(
        network_projected[:, :2]
    )

    k = min(
        neighbors,
        len(network_projected)
    )

    distances, indices = tree.query(
        surface_projected[:, :2],
        k=k
    )

    if k == 1:

        distances = distances[:, None]

        indices = indices[:, None]

    network_depth = (
        network_projected[indices, 2]
    )

    surface_depth = (
        surface_projected[:, 2, None]
    )

    # Positive if close to the projected network.
    lateral_score = (
        margin - distances
    )

    # Positive if the surface lies in front
    # of a nearby network sample.
    depth_score = (
        surface_depth
        - network_depth
        + depth_tolerance
    )

    joint_score = np.minimum(
        lateral_score,
        depth_score
    )

    scalar = np.max(
        joint_score,
        axis=1
    )

    require(
        np.isfinite(scalar).all(),
        "Nonfinite surface exposure field"
    )

    return scalar


def prepare_surface(
    surface,
    iterations=18,
    relaxation=0.025
):

    require(
        surface.n_points > 0
        and surface.n_cells > 0,
        "Empty molecular surface"
    )

    original_points = np.asarray(
        surface.points,
        dtype=float
    ).copy()

    mesh = (
        surface.copy(deep=True)
        .triangulate()
        .clean()
    )

    if iterations > 0:

        mesh = mesh.smooth(
            n_iter=iterations,
            relaxation_factor=relaxation,
            boundary_smoothing=False,
            feature_smoothing=False,
        )

    mesh = mesh.compute_normals(
        point_normals=True,
        cell_normals=False,
        consistent_normals=True,
        auto_orient_normals=True,
    )

    require(
        np.isfinite(mesh.points).all(),
        "Nonfinite surface coordinates"
    )

    require(
        np.array_equal(
            original_points,
            np.asarray(surface.points)
        ),
        "Input surface was modified"
    )

    return mesh


def finish_patch(mesh):

    if mesh.n_cells == 0:

        return mesh

    return (
        mesh.extract_surface()
        .triangulate()
        .clean()
        .compute_normals(
            point_normals=True,
            cell_normals=False,
            consistent_normals=True,
            auto_orient_normals=False,
        )
    )


def continuous_cutaway(
    surface,
    network_xyz,
    exposure_segments,
    camera,
    margin=0.80,
    minimum_retained=0.55,
):

    """
    Interpolate the exposure boundary across triangles.

    Unlike whole-cell deletion, scalar clipping
    can split triangles at the exposure boundary.
    """

    require(
        0 < minimum_retained < 1,
        "Invalid retained area requirement"
    )

    network_xyz = np.asarray(
        network_xyz,
        dtype=float
    )

    sampled = sample_segments(
        exposure_segments
    )

    samples = np.vstack([
        network_xyz,
        sampled
    ])

    mesh = prepare_surface(
        surface
    )

    original_area = float(
        mesh.area
    )

    require(
        np.isfinite(original_area)
        and original_area > 0,
        "Invalid original surface area"
    )

    selected_margin = float(
        margin
    )

    retained = None

    exposed = None

    retained_fraction = 0.0

    for attempt in range(12):

        field = exposure_scalar(
            np.asarray(mesh.points),
            samples,
            camera,
            margin=selected_margin,
        )

        mesh.point_data[
            "exposure_field"
        ] = field

        # Preserve negative scalar regions.
        retained = mesh.clip_scalar(
            scalars="exposure_field",
            value=0.0,
            invert=True,
        )

        # Complementary foreground regions.
        exposed = mesh.clip_scalar(
            scalars="exposure_field",
            value=0.0,
            invert=False,
        )

        retained = finish_patch(
            retained
        )

        exposed = finish_patch(
            exposed
        )

        retained_fraction = (
            float(retained.area)
            / original_area
        )

        if (
            retained_fraction
            >= minimum_retained
            and exposed.n_cells > 0
        ):

            break

        selected_margin *= 0.82

    require(
        retained is not None
        and retained.n_cells > 0,
        "Surface retention failed"
    )

    require(
        exposed is not None
        and exposed.n_cells > 0,
        "No foreground exposure generated"
    )

    require(
        retained_fraction
        >= minimum_retained,
        "Minimum retained surface area not achieved"
    )

    area_sum = (
        float(retained.area)
        + float(exposed.area)
    )

    area_error = abs(
        area_sum - original_area
    ) / original_area

    require(
        area_error < 0.01,
        "Surface partition area conservation failed"
    )

    report = {
        "status": "PASS_CONTINUOUS_CUTAWAY",

        "method": (
            "Interpolated camera-oriented "
            "scalar surface clipping"
        ),

        "original_faces": int(
            mesh.n_cells
        ),

        "retained_faces": int(
            retained.n_cells
        ),

        "exposed_faces": int(
            exposed.n_cells
        ),

        "original_area_A2": original_area,

        "retained_area_A2": float(
            retained.area
        ),

        "exposed_area_A2": float(
            exposed.area
        ),

        "retained_area_fraction": (
            retained_fraction
        ),

        "area_partition_relative_error": (
            float(area_error)
        ),

        "requested_margin_A": float(
            margin
        ),

        "effective_margin_A": float(
            selected_margin
        ),

        "network_samples": int(
            len(samples)
        ),

        "physical_cavity_detection": False,

        "molecular_coordinates_modified": False,
    }

    return retained, exposed, report
