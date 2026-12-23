"""Offline browser exporter for MolArch. No Trame dependency."""
from pathlib import Path
import hashlib
import html
import numpy as np
import pyvista as pv
import plotly.graph_objects as go


def mesh_trace(points, triangles, layer, color, opacity=1., vertexcolor=None, showlegend=True, hover=None):
    p=np.asarray(points,float); f=np.asarray(triangles,int)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all(): raise ValueError('Invalid points')
    if f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(p): raise ValueError('Invalid faces')
    if not 0<=opacity<=1: raise ValueError('Invalid opacity')
    kw={'color':color} if vertexcolor is None else {'vertexcolor':vertexcolor}
    return go.Mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],name=layer.replace('_',' ').title(),legendgroup=layer,showlegend=showlegend,opacity=opacity,flatshading=False,lighting=dict(ambient=.55,diffuse=.75,specular=.22,roughness=.5),hoverinfo='skip' if hover is None else 'text',text=hover,**kw)


def export_browser(target, meshes, labels, entries, counts, camera_position, focal, up, title):
    fig=go.Figure(); seen=set(); mesh_count=0
    for layer,mesh,kw,hover in meshes:
        # Use a copy: conversion must not mutate the static rendering mesh.
        poly=mesh.copy(deep=True)
        # Browser uses geometry and optional point RGBA only, not cell provenance.
        poly.cell_data.clear()
        if not isinstance(poly,pv.PolyData):
            poly=poly.extract_surface(pass_pointid=False,pass_cellid=False,algorithm='dataset_surface')
        poly=poly.triangulate()
        poly.cell_data.clear()
        if poly.faces.size % 4 or not np.all(poly.faces.reshape(-1,4)[:,0]==3):
            raise ValueError('Browser mesh contains non-triangular faces')
        p=np.asarray(poly.points); f=np.asarray(poly.faces).reshape(-1,4)[:,1:]
        show=layer not in seen; seen.add(layer)
        rgba=poly.point_data.get('NMA_RGBA') if kw.get('scalars')=='NMA_RGBA' else None
        if layer=='wireframe':
            edges=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[0,2]]]),axis=1),axis=0)
            segments=np.full((len(edges),3,3),np.nan); segments[:,:2,:]=p[edges]; q=segments.reshape(-1,3)
            fig.add_trace(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='lines',line=dict(color='#607C9B',width=1),opacity=.25,name='Wireframe',legendgroup=layer,showlegend=show,visible='legendonly',hoverinfo='skip'))
        else:
            vertexcolor=None; opacity=float(kw.get('opacity',1.))
            if rgba is not None:
                rgba=np.asarray(rgba); vertexcolor=rgba[:,:3].astype(np.uint8); opacity=float(np.mean(rgba[:,3])/255.)
            fig.add_trace(mesh_trace(p,f,layer,kw.get('color','#AAB5C1'),opacity,vertexcolor,show,hover))
            mesh_count+=1
    for layer,points,text in labels:
        p=np.asarray(points,float)
        fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='text',text=text,textfont=dict(size=12,color='#26394A'),name=layer.replace('_',' ').title(),legendgroup=layer,hoverinfo='skip'))
        seen.add(layer)
    if not mesh_count: raise RuntimeError('No molecular mesh traces exported')
    direction=np.asarray(camera_position)-np.asarray(focal); direction=direction/np.linalg.norm(direction)*2.1
    u=np.asarray(up,float); u=u/np.linalg.norm(u)
    cam=dict(eye=dict(zip('xyz',direction.tolist())),up=dict(zip('xyz',u.tolist())),projection=dict(type='orthographic'))
    hidden=dict(visible=False,showbackground=False)
    fig.update_layout(title=title,scene=dict(xaxis=hidden,yaxis=hidden,zaxis=hidden,aspectmode='data',camera=cam,dragmode='orbit'),legend=dict(groupclick='togglegroup',title=dict(text='Toggle layers')),margin=dict(l=0,r=0,t=55,b=0),paper_bgcolor='white',uirevision='molarch')
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    body=fig.to_html(full_html=False,include_plotlyjs=True,config=dict(responsive=True,displaylogo=False),default_height='78vh')
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(e.get(k,'')))+'</td>' for k in ('title','kind','geometry','interaction_id'))+'</tr>' for e in entries)
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>body{font:15px Arial,sans-serif;color:#26394a;margin:18px}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}</style></head><body>'+body+'<h2>Interaction register</h2><p>'+html.escape(f"Nodes: {counts['nodes']} | Core edges: {counts['core']} | Expanded edges: {counts['expanded']}")+'</p><p>Click legend items to toggle layers. Wireframe starts hidden. Uniform surface opacity; browser lighting differs from VTK. Docked coordinates and computational candidates, not experimental validation.</p><table><thead><tr><th>Record</th><th>Type</th><th>Geometry</th><th>Source ID</th></tr></thead><tbody>'+rows+'</tbody></table></body></html>'
    with target.open('x',encoding='utf-8') as f: f.write(page)
    return dict(requested=True,status='EXPORTED_NOT_BROWSER_VALIDATED',path=str(target),backend='plotly',layers=sorted(seen),mesh_traces=mesh_count,trace_count=len(fig.data),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),offline_bundle=True)
