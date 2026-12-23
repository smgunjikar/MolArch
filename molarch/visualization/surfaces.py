
import numpy as np
import pyvista as pv

from scipy.ndimage import gaussian_filter

from .structure import atom_coordinates


VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98
}


def molecular_surface(
    atoms,
    spacing=0.30,
    padding=3.0,
    radius_offset=0.0,
    smoothing_A=0.35,
    max_grid_points=12_000_000
):

    if not atoms:

        raise ValueError(
            "Cannot generate an empty surface"
        )

    if spacing <= 0:

        raise ValueError(
            "Grid spacing must be positive"
        )

    xyz = atom_coordinates(atoms)

    unknown = {
        atom.element for atom in atoms
        if atom.element not in VDW_RADII
    }

    if unknown:

        raise ValueError(
            f"Unsupported surface elements: {unknown}"
        )

    radii = np.asarray([
        VDW_RADII[atom.element]
        + radius_offset
        for atom in atoms
    ])

    if np.any(radii <= 0):

        raise ValueError(
            "Invalid atomic radii"
        )

    margin = (
        float(radii.max())
        + padding
    )

    lower = xyz.min(axis=0) - margin

    upper = xyz.max(axis=0) + margin

    dimensions = (
        np.ceil(
            (upper - lower) / spacing
        ).astype(int) + 1
    )

    grid_points = int(
        np.prod(
            dimensions,
            dtype=np.int64
        )
    )

    if grid_points > max_grid_points:

        raise MemoryError(
            f"Grid requires {grid_points:,} points; "
            f"limit is {max_grid_points:,}"
        )

    field = np.zeros(
        tuple(dimensions),
        dtype=np.float32
    )

    print(
        f"[INFO] Surface grid: "
        f"{tuple(dimensions)}"
    )

    print(
        f"[INFO] Grid points: "
        f"{grid_points:,}"
    )

    for center, radius in zip(
        xyz,
        radii
    ):

        low = np.maximum(
            np.floor(
                (center - radius - lower)
                / spacing
            ).astype(int),
            0
        )

        high = np.minimum(
            np.ceil(
                (center + radius - lower)
                / spacing
            ).astype(int) + 1,
            dimensions
        )

        axes = [
            lower[i]
            + np.arange(low[i], high[i])
            * spacing
            for i in range(3)
        ]

        xx, yy, zz = np.meshgrid(
            *axes,
            indexing="ij",
            sparse=True
        )

        distance_squared = (
            (xx - center[0]) ** 2
            + (yy - center[1]) ** 2
            + (zz - center[2]) ** 2
        )

        occupied = (
            distance_squared <= radius ** 2
        ).astype(np.float32)

        region = tuple(
            slice(low[i], high[i])
            for i in range(3)
        )

        np.maximum(
            field[region],
            occupied,
            out=field[region]
        )

    if smoothing_A > 0:

        field = gaussian_filter(
            field,
            sigma=smoothing_A / spacing
        )

    grid = pv.ImageData(
        dimensions=tuple(dimensions),
        spacing=(spacing,) * 3,
        origin=tuple(lower)
    )

    grid.point_data["occupancy"] = (
        field.ravel(order="F")
    )

    surface = grid.contour(
        isosurfaces=[0.5],
        scalars="occupancy"
    )

    surface = (
        surface.triangulate()
        .clean()
    )

    if (
        surface.n_points == 0
        or surface.n_cells == 0
    ):

        raise RuntimeError(
            "Protein surface generation failed"
        )

    surface = surface.compute_normals(
        point_normals=True,
        cell_normals=False,
        consistent_normals=True,
        auto_orient_normals=True
    )

    if not np.isfinite(
        surface.points
    ).all():

        raise RuntimeError(
            "Non-finite surface vertices"
        )

    print(
        f"[PASS] Surface vertices: "
        f"{surface.n_points:,}"
    )

    print(
        f"[PASS] Surface faces: "
        f"{surface.n_cells:,}"
    )

    return surface
