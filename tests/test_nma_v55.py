"""Numerical regression tests; no GPU or PyVista required."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'scripts' if (here.parent/'scripts'/'render_nma_v55.py').is_file() else here))
from render_nma_v55 import soft_opacity, project, network_edges, sample_edges, node_radii


def test_depth_fade_and_far_surface():
    samples=np.array([[0,0,0],[0,0,4]],float)
    surface=np.array([[0,0,2],[0,0,-1],[3,0,2],[1.8,0,2],[2.1,0,2]],float)
    a=soft_opacity(surface,samples)
    assert a[0]==pytest.approx(.025)
    assert a[1]==pytest.approx(.88)
    assert a[2]==pytest.approx(.88)
    assert a[3]<a[4]<a[2]


def test_monotonic_radius_and_no_input_mutation():
    surface=np.array([[x,0,2] for x in np.linspace(0,4,50)])
    samples=np.array([[0,0,0]],float); a=surface.copy(); b=samples.copy()
    assert np.all(soft_opacity(surface,samples,radius=2)<=soft_opacity(surface,samples,radius=1)+1e-12)
    assert np.array_equal(surface,a) and np.array_equal(samples,b)


def test_camera_projection():
    points=np.array([[1,2,3],[0,0,-1]],float)
    assert np.allclose(project(points,[0,0,20],[0,0,0],[0,1,0]),points)
    assert project(points,[0,0,-20],[0,0,0],[0,1,0])[0,2]==pytest.approx(-3)


def test_contact_policy():
    def atom(name,num): return SimpleNamespace(name=name,chain='A',residue_number=num,insertion_code='',residue_key=('A',num,'','GLY'))
    l=np.array([[0,0,0],[0,0,1]],float)
    p=np.array([[1,0,0],[2.3,0,0],[2.3,2,0]],float)
    ids,edges,c=network_edges(l,p,[atom('C',1),atom('N',2),atom('CA',2)],[(0,1)],5,4)
    assert len(ids)==3 and c['lp_proximity']==6 and c['peptide_candidate']==1 and c['pp_proximity']==1 and c['same_residue_excluded']==1
    assert len(edges)==9
    assert len(node_radii(2,ids,edges))==5
    assert sample_edges(np.vstack([l,p]),edges).shape[1]==3


def test_invalid_opacity():
    with pytest.raises(RuntimeError): soft_opacity(np.zeros((1,3)),np.zeros((1,3)),front=.9,back=.2)
