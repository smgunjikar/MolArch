
"""
MolArch NMA V5.2 advanced graphics engine.

Graphics configuration is independent of molecular
coordinates and scientific interaction classification.
"""

import numpy as np
import pyvista as pv


COLORS = {
    "ligand_C": "#FFD83D",
    "ligand_O": "#DF3545",
    "ligand_N": "#326AC1",
    "protein": "#FFAA28",
    "ligand_bond": "#C69B29",
    "LP": "#234DA8",
    "PP": "#759BD5",
    "hydrogen": "#219653",
    "hydrophobic": "#D49A25",
    "overlap": "#E33B42",
    "warning": "#F58A25",
    "ribbon": "#A6B1BD",
    "wireframe": "#697D90",
}


def configure_graphics(plotter, args):

    plotter.set_background("white")

    plotter.remove_all_lights()

    specifications = [
        ((1, 1, 2), 0.90),
        ((-1, 0.5, 1), 0.55),
        ((0, -1, -1), 0.40),
    ]

    for position, intensity in specifications:

        plotter.add_light(
            pv.Light(
                position=position,
                focal_point=(0, 0, 0),
                color="white",
                intensity=intensity,
                light_type="camera light",
            )
        )

    report = {
        "light_count": len(specifications),
        "ssao_requested": args.ssao,
        "depth_peeling_requested":
            args.depth_peeling,
        "pbr_requested": args.pbr,
        "anti_aliasing": args.aa,
        "projection": args.projection,
        "smooth_normals": True,
        "graphics_warnings": [],
    }

    if args.aa != "none":

        plotter.enable_anti_aliasing(
            args.aa
        )

    if args.depth_peeling:

        supported = (
            plotter.enable_depth_peeling(
                number_of_peels=16,
                occlusion_ratio=0.0,
            )
        )

        report["depth_peeling_setup"] = (
            bool(supported)
        )

        if not supported:

            report["graphics_warnings"].append(
                "Depth peeling support not confirmed"
            )

    if args.ssao:

        plotter.enable_ssao(
            radius=args.ao_radius,
            bias=args.ao_bias,
            kernel_size=args.ao_kernel,
            blur=True,
        )

        report["ssao_parameters"] = {
            "radius": args.ao_radius,
            "bias": args.ao_bias,
            "kernel": args.ao_kernel,
            "blur": True,
        }

    if args.projection == "orthographic":

        plotter.enable_parallel_projection()

    else:

        plotter.disable_parallel_projection()

    plotter.hide_axes()

    return report


def material(args, opacity=1.0):

    options = {
        "smooth_shading": True,
        "opacity": float(opacity),
        "show_scalar_bar": False,
    }

    if args.pbr:

        options.update({
            "pbr": True,
            "metallic": args.metallic,
            "roughness": args.roughness,
        })

    else:

        options.update({
            "ambient": 0.30,
            "diffuse": 0.75,
            "specular": args.specular,
            "specular_power": 32,
        })

    return options


def fit_camera(
    plotter,
    points,
    window_size,
    azimuth=35.0,
    elevation=20.0,
    padding=1.08,
    projection="orthographic",
):

    points = np.asarray(
        points,
        dtype=float,
    )

    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) == 0
        or not np.isfinite(points).all()
    ):

        raise ValueError(
            "Invalid camera fitting coordinates"
        )

    az = np.radians(azimuth)
    el = np.radians(elevation)

    direction = np.array([
        np.cos(el) * np.cos(az),
        np.cos(el) * np.sin(az),
        np.sin(el),
    ])

    up = np.array([0.0, 0.0, 1.0])

    right = np.cross(up, direction)

    right_norm = np.linalg.norm(right)

    if right_norm < 1e-8:

        up = np.array([0.0, 1.0, 0.0])

        right = np.cross(up, direction)

        right_norm = np.linalg.norm(right)

    right /= right_norm

    up = np.cross(direction, right)

    up /= np.linalg.norm(up)

    x = points @ right
    y = points @ up
    z = points @ direction

    center = (
        right * ((x.min() + x.max()) / 2)
        + up * ((y.min() + y.max()) / 2)
        + direction * ((z.min() + z.max()) / 2)
    )

    width = float(np.ptp(x))
    height = float(np.ptp(y))
    depth = float(np.ptp(z))

    aspect = (
        window_size[0] / window_size[1]
    )

    scale = max(
        height / 2,
        width / (2 * aspect),
        0.1,
    ) * padding

    distance = max(
        40.0,
        scale * 7.0,
        depth * 2.0,
    )

    position = (
        center + direction * distance
    )

    plotter.camera_position = [
        tuple(position),
        tuple(center),
        tuple(up),
    ]

    if projection == "orthographic":

        plotter.enable_parallel_projection()

        plotter.camera.parallel_scale = scale

    else:

        plotter.disable_parallel_projection()

        angle = np.degrees(
            2 * np.arctan(
                scale / max(
                    distance - depth / 2,
                    1.0,
                )
            )
        )

        plotter.camera.view_angle = float(
            np.clip(angle, 1.0, 120.0)
        )

    plotter.reset_camera_clipping_range()

    return {
        "azimuth": azimuth,
        "elevation": elevation,
        "projection": projection,
        "parallel_scale": float(scale),
        "projected_width_A": width,
        "projected_height_A": height,
        "padding": padding,
        "camera_center": center.tolist(),
        "camera_position": position.tolist(),
    }


def add_atom(
    plotter,
    xyz,
    radius,
    color,
    name,
    args,
):

    sphere = pv.Sphere(
        radius=radius,
        center=xyz,
        theta_resolution=36,
        phi_resolution=28,
    )

    return plotter.add_mesh(
        sphere,
        color=color,
        name=name,
        **material(args),
    )


def add_edge_batch(
    plotter,
    segments,
    radius,
    color,
    name,
    args,
    opacity=1.0,
):

    if not segments:

        return None

    points = []
    lines = []

    for start, end in segments:

        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)

        if np.linalg.norm(end - start) < 1e-8:

            continue

        index = len(points)

        points.extend([start, end])

        lines.extend([
            2,
            index,
            index + 1,
        ])

    if not points:

        return None

    mesh = pv.PolyData(
        np.asarray(points)
    )

    mesh.lines = np.asarray(
        lines,
        dtype=np.int64,
    )

    tubes = mesh.tube(
        radius=radius,
        n_sides=16,
        capping=True,
    )

    return plotter.add_mesh(
        tubes,
        color=color,
        name=name,
        **material(
            args,
            opacity=opacity,
        ),
    )
