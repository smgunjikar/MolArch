from pathlib import Path

import numpy as np
import pyvista as pv
import plotly.graph_objects as go

from PIL import Image

from molarch.geometry import (
    ELEMENT_COLORS,
    load_molecular_data,
    select_pocket_atoms,
    build_vdw_surface,
    residue_surface_colors,
    shortest_residue_contacts,
    ligand_bond_segments
)


def contact_endpoints(row):

    start = np.array([
        row.ligand_x,
        row.ligand_y,
        row.ligand_z
    ], dtype=float)

    end = np.array([
        row.protein_x,
        row.protein_y,
        row.protein_z
    ], dtype=float)

    return start, end


def dashed_segments(start, end, count=7):

    delta = end - start

    for i in range(count):

        a = start + delta * (i / count)

        b = start + delta * (
            (i + 0.55) / count
        )

        yield a, b


def render_tiff(
    path,
    stem,
    mesh,
    colors,
    mol,
    contacts
):

    plotter = pv.Plotter(
        off_screen=True,
        window_size=(4800, 3600)
    )

    plotter.set_background("white")

    try:

        surface = mesh.copy()

        surface.point_data["RGB"] = colors

        plotter.add_mesh(
            surface,
            scalars="RGB",
            rgb=True,
            opacity=0.25,
            show_edges=True,
            edge_color="#8BA2AE",
            line_width=0.35,
            smooth_shading=False,
            show_scalar_bar=False
        )

        xyz = mol.GetConformer().GetPositions()

        for start, end in ligand_bond_segments(mol):

            tube = pv.Line(
                start,
                end
            ).tube(
                radius=0.075,
                n_sides=12
            )

            plotter.add_mesh(
                tube,
                color="#263D50",
                smooth_shading=True
            )

        for atom in mol.GetAtoms():

            i = atom.GetIdx()

            element = atom.GetSymbol()

            sphere = pv.Sphere(
                radius=0.19 if element == "C" else 0.23,
                center=xyz[i],
                theta_resolution=24,
                phi_resolution=24
            )

            plotter.add_mesh(
                sphere,
                color=ELEMENT_COLORS.get(
                    element,
                    "#999999"
                ),
                smooth_shading=True
            )

        labels = []
        label_points = []

        for row in contacts.itertuples():

            start, end = contact_endpoints(row)

            for a, b in dashed_segments(start, end):

                plotter.add_mesh(
                    pv.Line(a, b).tube(
                        radius=0.035,
                        n_sides=8
                    ),
                    color="#D18445"
                )

            plotter.add_mesh(
                pv.Sphere(
                    radius=0.13,
                    center=end
                ),
                color="#D18445"
            )

            labels.append(
                f"{row.residue_label}\n"
                f"{row.distance_angstrom:.2f} A"
            )

            label_points.append(end)

        if label_points:

            plotter.add_point_labels(
                np.array(label_points),
                labels,
                font_size=28,
                text_color="#263D50",
                shape_color="white",
                shape_opacity=0.85,
                show_points=False,
                always_visible=True
            )

        plotter.add_text(
            "GEOMETRIC MOLECULAR ARCHITECTURE",
            position="upper_left",
            font_size=24,
            color="#263D50"
        )

        plotter.add_text(
            f"{stem.split('_beta-')[0]} | "
            "Beta-sitosterol acetate",
            position="upper_right",
            font_size=20,
            color="#263D50"
        )

        plotter.add_text(
            "Translucent mesh: vdW pocket envelope\n"
            "Orange dashed lines: shortest residue contacts\n"
            "Distances in angstroms",
            position="lower_left",
            font_size=18,
            color="#263D50"
        )

        plotter.enable_parallel_projection()

        plotter.view_isometric()
        plotter.reset_camera()

        plotter.camera.zoom(1.05)

        image = plotter.screenshot(
            return_img=True
        )

        Image.fromarray(image).convert("RGB").save(
            path,
            format="TIFF",
            compression="tiff_lzw",
            dpi=(600, 600)
        )

    finally:

        plotter.close()


def render_html(
    path,
    stem,
    mesh,
    colors,
    mol,
    contacts
):

    fig = go.Figure()

    faces = mesh.faces.reshape(-1, 4)[:, 1:]

    vertex_colors = [
        f"rgb({r},{g},{b})"
        for r, g, b in colors
    ]

    fig.add_trace(
        go.Mesh3d(
            x=mesh.points[:, 0],
            y=mesh.points[:, 1],
            z=mesh.points[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            vertexcolor=vertex_colors,
            opacity=0.25,
            flatshading=True,
            name="vdW pocket envelope",
            showlegend=True,
            hoverinfo="skip"
        )
    )

    # Triangulation wireframe.
    edges = set()

    for i, j, k in faces:

        edges.update([
            tuple(sorted((i, j))),
            tuple(sorted((j, k))),
            tuple(sorted((k, i)))
        ])

    x, y, z = [], [], []

    for i, j in sorted(edges):

        a = mesh.points[i]
        b = mesh.points[j]

        x.extend([a[0], b[0], None])
        y.extend([a[1], b[1], None])
        z.extend([a[2], b[2], None])

    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line=dict(
                color="#91A6B1",
                width=1
            ),
            opacity=0.20,
            name="Triangulated geometry",
            visible="legendonly",
            hoverinfo="skip"
        )
    )

    x, y, z = [], [], []

    for start, end in ligand_bond_segments(mol):

        x.extend([start[0], end[0], None])
        y.extend([start[1], end[1], None])
        z.extend([start[2], end[2], None])

    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line=dict(
                color="#263D50",
                width=6
            ),
            name="Ligand bonds",
            hoverinfo="skip"
        )
    )

    xyz = mol.GetConformer().GetPositions()

    elements = [
        atom.GetSymbol()
        for atom in mol.GetAtoms()
    ]

    labels = [
        f"Reference atom {i + 1}: {element}"
        for i, element in enumerate(elements)
    ]

    fig.add_trace(
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers",
            marker=dict(
                size=5,
                color=[
                    ELEMENT_COLORS.get(e, "#999999")
                    for e in elements
                ],
                opacity=1
            ),
            text=labels,
            hovertemplate="%{text}<extra></extra>",
            name="Ligand atoms"
        )
    )

    for index, row in enumerate(
        contacts.itertuples()
    ):

        start, end = contact_endpoints(row)

        label = (
            f"{row.residue_label}<br>"
            f"{row.ligand_atom} - {row.protein_atom}<br>"
            f"Distance: {row.distance_angstrom:.3f} Å"
        )

        fig.add_trace(
            go.Scatter3d(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                z=[start[2], end[2]],
                mode="lines",
                line=dict(
                    color="#D18445",
                    width=4,
                    dash="dash"
                ),
                text=[label, label],
                hovertemplate="%{text}<extra></extra>",
                name="Shortest residue contacts",
                legendgroup="contacts",
                showlegend=index == 0
            )
        )

        fig.add_trace(
            go.Scatter3d(
                x=[end[0]],
                y=[end[1]],
                z=[end[2]],
                mode="markers+text",
                text=[
                    f"{row.residue_label} "
                    f"({row.distance_angstrom:.2f} Å)"
                ],
                textposition="top center",
                marker=dict(
                    size=4,
                    color="#D18445"
                ),
                hovertext=[label],
                hovertemplate="%{hovertext}<extra></extra>",
                name="Residue labels",
                legendgroup="labels",
                showlegend=index == 0
            )
        )

    fig.update_layout(
        title=dict(
            text=(
                "Geometric Molecular Architecture"
                "<br><sup>"
                f"{stem}"
                "</sup>"
            ),
            x=0.03
        ),
        template="plotly_white",
        paper_bgcolor="white",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            camera=dict(
                eye=dict(
                    x=1.5,
                    y=1.5,
                    z=1.5
                ),
                projection=dict(
                    type="orthographic"
                )
            )
        ),
        legend=dict(
            x=0.01,
            y=0.99
        ),
        margin=dict(
            l=0,
            r=0,
            t=85,
            b=0
        )
    )

    fig.write_html(
        str(path),
        include_plotlyjs=True,
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False
        }
    )


def render_gma(
    root,
    stem,
    spacing=0.35,
    pocket_cutoff=6.0
):

    root = Path(root)

    protein, ligand, mol, contacts = (
        load_molecular_data(root, stem)
    )

    xyz = mol.GetConformer().GetPositions()

    pocket = select_pocket_atoms(
        protein,
        xyz,
        cutoff=pocket_cutoff
    )

    mesh = build_vdw_surface(
        pocket,
        spacing=spacing
    )

    colors = residue_surface_colors(
        mesh,
        pocket,
        contacts
    )

    shortest = shortest_residue_contacts(
        contacts
    )

    tiff = (
        root / "outputs" / "figures"
        / "gma" / f"{stem}_GMA.tiff"
    )

    html = (
        root / "outputs" / "html"
        / "gma" / f"{stem}_GMA.html"
    )

    mesh_path = (
        root / "outputs" / "intermediate"
        / "geometry" / f"{stem}_GMA.vtp"
    )

    for path in (tiff, html, mesh_path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    mesh.point_data["RGB"] = colors

    mesh.save(str(mesh_path))

    render_tiff(
        tiff,
        stem,
        mesh,
        colors,
        mol,
        shortest
    )

    render_html(
        html,
        stem,
        mesh,
        colors,
        mol,
        shortest
    )

    with Image.open(tiff) as image:

        if image.size != (4800, 3600):
            raise ValueError("TIFF dimension mismatch")

        dpi = image.info.get("dpi", (0, 0))

        if not np.allclose(dpi, (600, 600)):
            raise ValueError("TIFF DPI mismatch")

        if image.info.get("compression") != "tiff_lzw":
            raise ValueError("TIFF compression mismatch")

    return {
        "complex": stem,
        "status": "PASS",
        "surface_type": "vdW sphere-union envelope",
        "grid_spacing_angstrom": spacing,
        "pocket_cutoff_angstrom": pocket_cutoff,
        "pocket_heavy_atoms": len(pocket),
        "mesh_vertices": mesh.n_points,
        "mesh_faces": mesh.n_cells,
        "ligand_atoms": mol.GetNumAtoms(),
        "ligand_bonds": mol.GetNumBonds(),
        "total_contacts": len(contacts),
        "displayed_contacts": len(shortest),
        "tiff": str(tiff),
        "html": str(html),
        "mesh": str(mesh_path),
        "tiff_size_bytes": tiff.stat().st_size,
        "html_size_bytes": html.stat().st_size
    }