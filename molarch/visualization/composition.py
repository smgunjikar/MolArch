
import numpy as np


def unit(vector):

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if norm <= 1e-10:
        raise ValueError("Invalid camera vector")

    return vector / norm


def configure_molecular_camera(
    plotter,
    ligand_xyz,
    visible_points,
    window_size,
    padding=1.12,
    azimuth=15.0,
    elevation=10.0
):

    ligand_xyz = np.asarray(
        ligand_xyz,
        dtype=float
    )

    points = np.asarray(
        visible_points,
        dtype=float
    )

    center = ligand_xyz.mean(axis=0)

    _, _, vh = np.linalg.svd(
        ligand_xyz - center,
        full_matrices=False
    )

    right = unit(vh[0])

    up = unit(vh[1])

    if right[np.argmax(np.abs(right))] < 0:
        right *= -1

    if up[np.argmax(np.abs(up))] < 0:
        up *= -1

    view = unit(np.cross(right, up))

    a = np.deg2rad(azimuth)

    e = np.deg2rad(elevation)

    view = unit(
        np.cos(e) * np.cos(a) * view
        + np.cos(e) * np.sin(a) * right
        + np.sin(e) * up
    )

    right = unit(
        np.cross(up, view)
    )

    up = unit(
        np.cross(view, right)
    )

    x = points @ right

    y = points @ up

    z = points @ view

    focal = (
        right * (x.min() + x.max()) / 2
        + up * (y.min() + y.max()) / 2
        + view * (z.min() + z.max()) / 2
    )

    aspect = (
        window_size[0] / window_size[1]
    )

    half_width = np.ptp(x) / 2

    half_height = np.ptp(y) / 2

    scale = max(
        half_height,
        half_width / aspect
    ) * padding

    distance = max(40.0, scale * 6.0)

    plotter.camera_position = [
        tuple(focal + view * distance),
        tuple(focal),
        tuple(up)
    ]

    plotter.enable_parallel_projection()

    plotter.camera.parallel_scale = float(
        scale
    )

    plotter.reset_camera_clipping_range()

    return {
        "projection": "orthographic",
        "parallel_scale": float(scale),
        "padding": float(padding),
        "azimuth_deg": float(azimuth),
        "elevation_deg": float(elevation),
        "focal_point": focal.tolist()
    }


def simplify_display_surface(
    surface,
    reduction=0.65
):

    if not 0 <= reduction < 1:

        raise ValueError(
            "Invalid mesh reduction"
        )

    display = (
        surface.copy(deep=True)
        .triangulate()
    )

    if reduction > 0:

        display = display.decimate_pro(
            reduction,
            preserve_topology=True
        )

    if display.n_cells == 0:

        raise RuntimeError(
            "Display mesh is empty"
        )

    if not np.isfinite(display.points).all():

        raise RuntimeError(
            "Invalid display mesh"
        )

    return display
