from molarch.visualization.geometry_inset import reconstruct_geometry
from .test_mic_v3_atlas import records, atlas
import pytest

def test_numbered_register(atlas):
    assert [r["number"] for r in atlas[1]["register"]] == list(range(1, 7))

def test_geometry_inset(atlas):
    inset, = atlas[1]["geometry_insets"]
    assert inset["status"] == "PASS_GEOMETRY_INSET"
    assert inset["distance_error_A"] <= 0.02
    assert inset["original_coordinates_modified"] is False

def test_inconsistent_triangle():
    with pytest.raises(ValueError):
        reconstruct_geometry(dict(donor_hydrogen_distance_A=1, hydrogen_acceptor_distance_A=2, donor_acceptor_distance_A=10, DHA_angle_deg=180))
