"""MolArch NMA V6.6C integration candidate. Run from project root.
Uses normalized docked coordinates and existing MolArch source/anchor/export APIs.
No source files are modified. This is a visualization, not an energetic model.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COLORS = dict(ligand='#F4C83E', oxygen='#E83E4D', protein='#F39A25',
              bonds='#BC8B23', lp='#2454AD', pp='#799CD2', peptide='#65758A',
              surface='#C1C8CF', selected='#23A75B', ribbon='#8299AE')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def network_edges(ligand_xyz, protein_xyz, atoms, ligand_bonds, lp_cutoff, pp_cutoff):
    """Independent reconstruction of V5.3-style geometric edge categories.
    Peptide candidates: adjacent same-chain C/N, blank insertion codes, 1.15-1.55 A.
    Unresolved inter-residue pairs <2 A remain explicitly separate.
    """
    require(lp_cutoff > 0 and pp_cutoff > 0, 'Cutoffs must be positive')
    n = len(ligand_xyz)
    lp = [(i, j) for i, js in enumerate(cKDTree(protein_xyz).query_ball_point(ligand_xyz, lp_cutoff))
          for j in sorted(js)]
    ids = sorted({j for _,j in lp})
    require(bool(ids), 'No contacting protein atoms')
    edges = [('ligand_connectivity', min(i,j), max(i,j)) for i,j in ligand_bonds]
    edges += [('lp_proximity', i, n+j) for i,j in lp]
    counts = Counter()
    for ii,jj in sorted(cKDTree(protein_xyz[ids]).query_pairs(pp_cutoff)):
        i,j = ids[ii],ids[jj]
        a,b = atoms[i],atoms[j]
        if a.residue_key == b.residue_key:
            counts['same_residue_excluded'] += 1
            continue
        d = np.linalg.norm(protein_xyz[i]-protein_xyz[j])
        first,last = sorted((a,b), key=lambda x:x.residue_number)
        peptide = (first.chain == last.chain and bool(first.chain) and
                   not first.insertion_code.strip() and not last.insertion_code.strip() and
                   last.residue_number-first.residue_number == 1 and
                   first.name.strip() == 'C' and last.name.strip() == 'N' and 1.15 <= d <= 1.55)
        kind = 'peptide_candidate' if peptide else ('unresolved_short' if d < 2.0 else 'pp_proximity')
        edges.append((kind,n+i,n+j))
    edges.sort()
    require(len({(i,j) for _,i,j in edges})==len(edges), 'Duplicate endpoint pair')
    counts.update(k for k,_,_ in edges)
    return ids, edges, dict(counts)


def sample_edges(xyz, edges, spacing=.30):
    require(spacing > 0, 'Invalid sample spacing')
    pieces = []
    for _,i,j in edges:
        length = float(np.linalg.norm(xyz[i]-xyz[j]))
        pieces.append(np.linspace(xyz[i], xyz[j], max(2,int(np.ceil(length/spacing))+1)))
    require(bool(pieces), 'No edge samples')
    return np.vstack(pieces)


def project(xyz, position, focal, up):
    v = np.asarray(position,float)-np.asarray(focal,float)
    v /= np.linalg.norm(v)
    r = np.cross(np.asarray(up,float),v)
    r /= np.linalg.norm(r)
    u = np.cross(v,r)
    return (np.asarray(xyz,float)-focal) @ np.column_stack([r,u,v])


def soft_opacity(surface, samples, radius=1.8, feather=.65, back=.88, front=.025, depth_fade=.45):
    """Both inputs are projected XYZ, depth positive toward camera.
    Continuous max of radial/depth weights: no face deletion or geometry changes.
    An illustrative, camera-conditioned opacity mask, not a physical cavity.
    """
    require(radius>0 and feather>0 and depth_fade>0 and 0<=front<=back<=1, 'Invalid opacity settings')
    require(len(samples)>0 and np.isfinite(samples).all() and np.isfinite(surface).all(), 'Invalid samples')
    tree = cKDTree(samples[:,:2]); weights = np.zeros(len(surface))
    for start in range(0,len(surface),512):
        block=surface[start:start+512]
        for k,ids in enumerate(tree.query_ball_point(block[:,:2], radius+feather)):
            if not ids: continue
            q=samples[ids]; point=block[k]
            radial=smoothstep((radius+feather-np.linalg.norm(q[:,:2]-point[:2],axis=1))/feather)
            depth=smoothstep((point[2]-q[:,2]+.10)/depth_fade)
            weights[start+k]=np.max(radial*depth)
    return back-(back-front)*weights


def node_radii(ligand_n, ids, edges):
    degree=Counter(x for kind,i,j in edges if kind=='lp_proximity' for x in (i,j))
    return {i: (.19 if i<ligand_n else .23)+.055*np.sqrt(degree[i])
            for i in list(range(ligand_n))+[ligand_n+j for j in ids]}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',default='1AAP'); p.add_argument('--mode',choices=['embedded','hybrid','ribbon','atomic'],default='embedded')
    p.add_argument('--palette',choices=['contrast','blue'],default='contrast')
    for flag,default in [('cutoff',5.),('protein-cutoff',4.),('context',10.),('spacing',.22),('azimuth',120.),('elevation',25.),('padding',1.07),('radius',1.8),('feather',.65),('surface-opacity',.88),('front-opacity',.025),('ribbon-opacity',.35),('node-scale',1.25),('edge-scale',.85),('ao-radius',1.2),('ao-bias',.025),('roughness',.5),('metallic',0.)]:
        p.add_argument('--'+flag,type=float,default=default)
    p.add_argument('--ao-kernel',type=int,default=64)
    p.add_argument('--aa',choices=['fxaa','msaa','ssaa','none'],default='fxaa')
    for flag,default in [('ssao',False),('depth-peeling',True),('pbr',False),('wireframe',False),('lp',True),('pp',True),('peptide',True),('chemical',True),('sterics',True),('markers',True),('residue-labels',True),('uniform-surface',False),('html',False),('interactive',False),('preview',True)]:
        p.add_argument('--'+flag,action=argparse.BooleanOptionalAction,default=default)
    p.add_argument(
        '--policy',
        choices=['auto', 'chemistry', 'geometry'],
        default='auto'
    )
    p.add_argument(
        '--display',
        choices=['residue', 'all'],
        default='residue'
    )
    return p


def compose(pixels, identifier, args, counts, entries, legend, scale):
    from PIL import Image, ImageDraw, ImageFont
    out=Image.new('RGB',(1600*scale,1200*scale),'white'); d=ImageDraw.Draw(out)
    font_root=Path(os.environ.get('WINDIR',r'C:\Windows'))/'Fonts'
    def font(size,bold=False):
        name='arialbd.ttf' if bold else 'arial.ttf'
        for path in (font_root/name,Path('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')):
            try: return ImageFont.truetype(str(path),size*scale)
            except OSError: pass
        return ImageFont.load_default(size=size*scale)
    def xy(x,y): return (int(x*scale),int(y*scale))
    def text(x,y,s,size=18,bold=False,color='#26394A'):
        f=font(size,bold); b=d.textbbox(xy(x,y),s,font=f)
        require(b[2]<=out.width and b[3]<=out.height,'Figure text exceeds canvas: '+s)
        d.text(xy(x,y),s,font=f,fill=color)
    def rect(x,y,w,h,fill): d.rectangle((*xy(x,y),*xy(x+w,y+h)),fill=fill)
    text(28,18,f'MolArch NMA V6.6C | {identifier}',34,True)
    text(28,60,f'{args.mode.capitalize()} spatial network | L-P {args.cutoff:g} Å | P-P {args.protein_cutoff:g} Å',21)
    out.paste(Image.fromarray(pixels).convert('RGB'),xy(20,100))
    rect(1130,105,445,min(855,max(170,110+70*min(len(entries),10)+(45 if len(entries)>10 else 0))),'#F2F5F8'); text(1150,123,'Interaction register',24,True)
    coverage = getattr(args, 'chemistry_coverage', None)

    coverage_text = (
        f'Local coverage: {coverage:.2%}'
        if coverage is not None
        else 'Chemistry unavailable'
    )

    if args.policy == 'geometry':
        coverage_text = 'Chemical display disabled'

    text(
        1150,157,coverage_text,
        17,color='#62778A'
    )
    shown=entries[:10]
    for k,e in enumerate(shown):
        y=192+k*70; rect(1146,y,413,63,'white'); rect(1146,y,5,63,e['color'])
        text(1158,y+3,e['title'],17,True); text(1158,y+23,e['kind'],15,color=e['color']); text(1158,y+42,e['geometry'],15)
    if len(entries)>len(shown): text(1150,910,f'+ {len(entries)-len(shown)} more records in JSON',16)
    if not entries: text(1150,200,'No displayed classified records',17)
    for k,(label,color) in enumerate(legend):
        x=28+(k%4)*395; y=978+(k//4)*24
        rect(x,y+4,21,14,color); text(x+28,y,label,17)
    text(28,1080,f"Nodes: {counts['nodes']} | Core edges: {counts['core']} | Expanded edges: {counts['expanded']} | Records displayed: {len(entries)}",21,True)
    text(28,1113,'Blue edges: geometric proximity. Gray peptide edges: topology candidates. Node radius: L-P degree.',18)
    excluded = getattr(args, 'excluded_residues', [])

    footer = (
        'Excluded chemistry targets: ' + ', '.join(excluded)
        if excluded
        else 'Surface opacity is a display operation, not a physical cavity.'
    )

    text(28,1142,footer,18)
    text(28,1170,'Docked coordinates; chemical candidates and steric warnings are not experimental validation.',17,color='#62778A')
    return np.asarray(out).copy()


def main():
    args=parser().parse_args()
    require(not(args.ssao and args.depth_peeling),'Choose SSAO or depth peeling for this validated comparison; do not combine them')
    require(not(args.depth_peeling and args.aa=='msaa'),'Use FXAA/SSAA/none with depth peeling')
    require(not(args.interactive and args.html),'Use separate local viewer and HTML runs')
    require(args.padding>=1 and args.node_scale>0 and args.edge_scale>0,'Invalid scale')
    require(0<=args.front_opacity<=args.surface_opacity<=1 and 0<=args.ribbon_opacity<=1,'Invalid opacity')
    require(0<=args.metallic<=1 and 0<=args.roughness<=1 and args.ao_kernel>0,'Invalid graphics settings')
    import pyvista as pv
    from molarch.visualization.structure import resolve_complex, load_protein_atoms, load_ligand, atom_coordinates, select_pocket
    from molarch.visualization.surfaces import molecular_surface
    from molarch.visualization.composition import configure_molecular_camera
    from molarch.visualization.nma_chemistry import (
        load_chemistry,
        select_display_records,
    )
    from molarch.visualization.interaction_rendering import record_style, dashed_tube
    from molarch.visualization.secondary import assign_secondary_structure
    from molarch.visualization.ribbons import build_secondary_ribbons
    from molarch.visualization.export import capture_plotter, export_image_bundle, write_json_report, unique_run_id

    stem,protein_path,ligand_path=resolve_complex(ROOT,args.only)
    atoms=load_protein_atoms(protein_path); mol,l=load_ligand(ligand_path); l=np.asarray(l,float)
    p=atom_coordinates(atoms); before_l=l.copy(); before_p=p.copy(); n=len(l); xyz=np.vstack([l,p])
    input_hashes = {
        'protein': hashlib.sha256(
            Path(protein_path).read_bytes()
        ).hexdigest(),
        'ligand': hashlib.sha256(
            Path(ligand_path).read_bytes()
        ).hexdigest(),
    }

    chemistry = load_chemistry(
        ROOT, stem, protein_path, ligand_path,
        mol, l, atoms, p
    )

    available = (
        chemistry['chemistry_status'] != 'UNAVAILABLE'
    )

    if args.policy == 'chemistry':
        require(available, 'Local chemistry unavailable')

    all_records = chemistry['records']

    records = (
        select_display_records(
            all_records, mode=args.display
        )
        if available and args.policy != 'geometry'
        else []
    )

    mappings = [
        {
            'interaction_id': r['interaction_id'],
            'ligand_index': r['ligand_index'],
            'protein_index': r['protein_index'],
            'protein_residue': r['protein_residue'],
            'protein_atom': r['protein_atom'],
        }
        for r in records
    ]

    source_report = {
        'chemistry_status': chemistry['chemistry_status'],
        'coverage': chemistry['coverage'],
        'source_report': chemistry.get('source_report'),
        'source_sha256': chemistry.get('source_sha256'),
        'excluded_residues': chemistry['excluded_residues'],
        'source_records': len(all_records),
        'selected_records': len(records),
        'policy': args.policy,
        'display': args.display,
        'publication_ready': False,
    }

    anchor_report = {
        'status': chemistry.get(
            'anchor_validation', 'NOT_AVAILABLE'
        ),
        'maximum_distance_error_A': max(
            (r['distance_error_A'] for r in all_records),
            default=0.0
        ),
    }

    ids,edges,raw_counts=network_edges(l,p,atoms,[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in mol.GetBonds()],args.cutoff,args.protein_cutoff)
    counts=dict(nodes=n+len(ids),ligand_nodes=n,protein_nodes=len(ids),ligand_bonds=raw_counts.get('ligand_connectivity',0),lp=raw_counts.get('lp_proximity',0),pp=raw_counts.get('pp_proximity',0),peptide=raw_counts.get('peptide_candidate',0),unresolved=raw_counts.get('unresolved_short',0))
    counts['core']=counts['ligand_bonds']+counts['lp']+counts['pp']; counts['expanded']=len(edges)
    if args.only.upper()=='1AAP' and args.cutoff==5 and args.protein_cutoff==4:
        require(tuple(counts[k] for k in ('nodes','ligand_bonds','lp','pp','peptide','expanded'))==(70,36,172,28,3,239),'1AAP baseline counts changed; inspect before rendering')
        # Geometry baseline retained; chemistry baseline updated.
    require(
        len(records) == len(mappings),
        'Record mapping count mismatch'
    )

    # Include validated chemical endpoints even when
    # outside the independent geometric network cutoff.

    geometry_ids = set(ids)

    chemical_ids = {
        m['protein_index'] for m in mappings
    }

    ids = sorted(geometry_ids | chemical_ids)

    counts['geometry_protein_nodes'] = len(geometry_ids)
    counts['chemical_only_protein_nodes'] = len(
        chemical_ids - geometry_ids
    )
    counts['protein_nodes'] = len(ids)
    counts['nodes'] = n + len(ids)

    selected_keys={atoms[m['protein_index']].residue_key for m in mappings}
    context=select_pocket(atoms,l,cutoff=args.context,whole_residues=True)
    surface=None; ribbons=[]; secondary_report=None
    if args.mode in ('embedded','hybrid'):
        surface=molecular_surface(context,spacing=args.spacing,smoothing_A=.35)
    if args.mode in ('hybrid','ribbon'):
        assignments,secondary_report=assign_secondary_structure(protein_path)
        ribbons=build_secondary_ribbons(atoms,assignments)
    radii=node_radii(n,ids,edges); groups={}; entries=[]; legend=[]; browser_meshes=[]; browser_labels=[]
    scale=1 if args.preview else 3; view_size=(1090*scale,860*scale)
    if args.interactive: view_size=(1280,900)
    plot=pv.Plotter(off_screen=not args.interactive,window_size=view_size,lighting='none')
    plot.set_background('white'); plot.hide_axes()
    def add(layer,mesh,**kw):
        hover=kw.pop("browser_hover",None)
        if args.html: browser_meshes.append((layer,mesh.copy(deep=True),dict(kw),hover))
        actor=plot.add_mesh(mesh,show_scalar_bar=False,reset_camera=False,**kw); groups.setdefault(layer,[]).append(actor); return actor
    def material():
        return dict(pbr=True,metallic=args.metallic,roughness=args.roughness,smooth_shading=True) if args.pbr else dict(smooth_shading=True,ambient=.26,diffuse=.78,specular=.24,specular_power=28)
    def tubes(rows,radius):
        seg=np.asarray([[xyz[i],xyz[j]] for _,i,j in rows]); points=seg.reshape(-1,3)
        mesh=pv.PolyData(points); mesh.lines=np.column_stack([np.full(len(rows),2),np.arange(2*len(rows)).reshape(-1,2)]).ravel()
        return mesh.tube(radius=radius,n_sides=12,capping=True)
    try:
        for pos,intensity in [((-.8,.9,1.),1.35 if args.pbr else .75),((.9,.3,1.),.85 if args.pbr else .42),((.1,-.8,-1.),.55 if args.pbr else .25)]:
            plot.add_light(pv.Light(position=pos,focal_point=(0,0,0),light_type='camera light',intensity=intensity))
        if args.aa!='none': plot.enable_anti_aliasing(args.aa)
        if args.ssao: plot.enable_ssao(radius=args.ao_radius,bias=args.ao_bias,kernel_size=args.ao_kernel,blur=True)
        if args.depth_peeling: plot.enable_depth_peeling(number_of_peels=16,occlusion_ratio=0.)
        # Bound camera to actual visible molecular geometry, including sphere radii.
        node_ids=list(radii); pos=xyz[node_ids]; maxr=max(radii.values())*args.node_scale
        visible=[pos-maxr,pos+maxr]+([surface.points] if surface is not None else [])+[r['mesh'].points for r in ribbons]
        camera=configure_molecular_camera(plot,l,np.vstack(visible),view_size,padding=args.padding,azimuth=args.azimuth,elevation=args.elevation)
        camera_position=np.asarray(plot.camera.position); focal=np.asarray(plot.camera.focal_point); up=np.asarray(plot.camera.up)
        displayed_edges=[]; layer_styles={'ligand_connectivity':('bonds',.075,True,'Ligand connectivity'),'lp_proximity':('lp',.024,args.lp,'L-P proximity'),'pp_proximity':('pp',.020,args.pp,'P-P proximity'),'peptide_candidate':('peptide',.042,args.peptide,'Peptide candidate'),'unresolved_short':('oxygen',.045,args.sterics,'Unresolved short pair')}
        for kind,(color_key,width,enabled,label) in layer_styles.items():
            rows=[e for e in edges if e[0]==kind]
            if not enabled or not rows: continue
            displayed_edges.extend(rows); add(kind,tubes(rows,width*args.edge_scale),color=COLORS[color_key],**material()); legend.append((label,COLORS[color_key]))
        for i in node_ids:
            color=COLORS['protein'] if i>=n else COLORS['oxygen'] if mol.GetAtomWithIdx(i).GetSymbol()=='O' else COLORS['ligand']
            add('nodes',pv.Sphere(radius=radii[i]*args.node_scale,center=xyz[i],theta_resolution=32,phi_resolution=24),color=color,browser_hover=(f"Ligand atom {i}: {mol.GetAtomWithIdx(i).GetSymbol()}" if i<n else f"{atoms[i-n].label} {atoms[i-n].name}"),**material())
        legend=[('Ligand carbon',COLORS['ligand']),('Ligand oxygen',COLORS['oxygen']),('Protein atom',COLORS['protein'])]+legend
        surface_report=None
        if surface is not None:
            # Surface RGBA assigned on ONE intact mesh; no clipping or duplicate solid surfaces.
            context_xyz=atom_coordinates(context)
            nearest=cKDTree(context_xyz).query(surface.points,k=min(4,len(context)))
            dist,idx=nearest; dist=np.asarray(dist).reshape(surface.n_points,-1); idx=np.asarray(idx).reshape(surface.n_points,-1)
            membership=np.array([a.residue_key in selected_keys for a in context],float)
            w=np.exp(-(dist-dist.min(axis=1,keepdims=True))/.30); mix=(w*membership[idx]).sum(axis=1)/w.sum(axis=1)
            base=np.array([193,200,207]); highlight=np.array([35,167,91] if args.palette=='contrast' else [66,132,210]); rgb=base+(highlight-base)*mix[:,None]
            uniform=args.uniform_surface or args.interactive or args.html
            exposure_edges=displayed_edges+[(
                'annotation',m['ligand_index'],n+m['protein_index'])
                for rec,m in zip(records,mappings)
                if (args.sterics if rec['interaction_type']=='geometric_overlap' else args.chemical)]
            samples=np.vstack([xyz[node_ids],sample_edges(xyz,exposure_edges)])
            alpha=np.full(surface.n_points,args.surface_opacity if args.uniform_surface else min(args.surface_opacity,.26)) if uniform else soft_opacity(project(surface.points,camera_position,focal,up),project(samples,camera_position,focal,up),args.radius,args.feather,args.surface_opacity,args.front_opacity)
            surface.point_data['NMA_RGBA']=np.round(np.column_stack([rgb,255*alpha])).astype(np.uint8)
            orig_points=surface.points.copy(); orig_faces=surface.faces.copy(); orig_area=float(surface.area)
            add('surface',surface,scalars='NMA_RGBA',rgb=True,**material()); legend.append(('Selected residue surface','#23A75B' if args.palette=='contrast' else '#4284D2'))
            if args.wireframe:
                wire=surface.copy(deep=True); rgba=wire.point_data['NMA_RGBA'].copy(); rgba[:,:3]=[96,124,155]; rgba[:,3]=np.round(rgba[:,3]*.30).astype(np.uint8); wire.point_data['NMA_RGBA']=rgba
                add('wireframe',wire,scalars='NMA_RGBA',rgb=True,style='wireframe',line_width=.6,lighting=False)
            require(np.array_equal(surface.points,orig_points) and np.array_equal(surface.faces,orig_faces),'Surface geometry changed')
            surface_report=dict(vertices=surface.n_points,faces=surface.n_cells,area_A2=orig_area,deleted_faces=0,alpha_min=float(alpha.min()),alpha_max=float(alpha.max()),alpha_mean=float(alpha.mean()),uniform=bool(uniform),camera_conditioned=not uniform)
        if surface is not None: legend.append(('Protein surface',COLORS['surface']))
        for r in ribbons:
            add('ribbons',r['mesh'],color=COLORS['ribbon'],opacity=args.ribbon_opacity,**material())
        if ribbons: legend.append(('Protein ribbon',COLORS['ribbon']))
        marker_points=[]; marker_labels=[]; residue_points={}
        # Stable sorted records, identity is the source interaction_id (display numbers are local).
        ordered=sorted(zip(records,mappings),key=lambda rm:(0 if rm[0]['interaction_type']=='geometric_overlap' else 1 if rm[0]['interaction_type'] in ('HBAcceptor','HBDonor') else 2,rm[0]['interaction_id']))
        for rec,mapping in ordered:
            kind=rec['interaction_type']; is_overlap=kind=='geometric_overlap'
            if not (args.sterics if is_overlap else args.chemical): continue
            start=l[mapping['ligand_index']]; end=p[mapping['protein_index']]; style=record_style(rec)
            tube=dashed_tube(start,end,radius=max(.065,float(style['radius'])),dash_length=style.get('dash',.22),gap_length=style.get('gap',.13))
            add('sterics' if is_overlap else 'chemical',tube,color=style['color'],**material())
            number=f'{len(entries)+1:02d}'; title=f"{number} | {mapping['protein_residue']} {mapping['protein_atom']} | {mol.GetAtomWithIdx(mapping['ligand_index']).GetSymbol()}[{mapping['ligand_index']}]"
            geom=f"D: {rec['distance_A']:.2f} Å"
            multiplicity = rec.get('represented_records', 1)
            if multiplicity > 1:
                geom += f" | n={multiplicity}"
            if is_overlap: geom+=f" | overlap {rec['overlap_A']:.2f} Å"
            elif rec.get('DHA_angle_deg') is not None: geom+=f" | angle {rec['DHA_angle_deg']:.1f}°"
            label='Large overlap warning' if is_overlap and rec.get('severity')=='large_overlap' else 'Overlap warning' if is_overlap else 'H-bond candidate' if kind in ('HBAcceptor','HBDonor') else 'Hydrophobic candidate' if kind=='Hydrophobic' else kind
            entries.append(dict(title=title,kind=label,geometry=geom,color=style['color'],interaction_id=rec['interaction_id'],ligand_index=mapping['ligand_index'],protein_index=mapping['protein_index']))
            marker_points.append((start+end)/2); marker_labels.append(number)
            residue_points.setdefault(mapping['protein_residue'],[]).append(end)
        if args.markers and marker_points:
            if args.html: browser_labels.append(('markers',np.asarray(marker_points),list(marker_labels)))
            actor=plot.add_point_labels(np.asarray(marker_points),marker_labels,font_size=16*scale,text_color='#26394A',shape_color='white',shape_opacity=.85,always_visible=True,show_points=False,name='interaction_numbers',reset_camera=False); groups['markers']=[actor]
        if args.residue_labels and residue_points:
            if args.html: browser_labels.append(('residue_labels',np.array([np.mean(v,axis=0) for v in residue_points.values()]),list(residue_points)))
            actor=plot.add_point_labels(np.array([np.mean(v,axis=0) for v in residue_points.values()]),list(residue_points),font_size=19*scale,text_color='#26394A',shape_color='white',shape_opacity=.85,always_visible=True,show_points=False,name='residue_labels',reset_camera=False); groups['residue_labels']=[actor]
        for e in entries:
            item=(e['kind'],e['color'])
            if item not in legend: legend.append(item)
        require(len(legend)<=16,'Too many legend entries for this layout')
        if args.interactive:
            keys=['n','b','l','p','t','s','w','r','c','o','m','i','u']; layers=['nodes','ligand_connectivity','lp_proximity','pp_proximity','peptide_candidate','surface','wireframe','ribbons','chemical','sterics','markers','residue_labels','unresolved_short']
            for key,layer in zip(keys,layers):
                actors=groups.get(layer,[])
                if actors:
                    def toggle(items=actors):
                        state=not bool(items[0].GetVisibility())
                        for a in items: a.SetVisibility(state)
                        plot.render()
                    plot.add_key_event(key,toggle)
            plot.reset_camera_clipping_range()
            print('Viewer controls:',dict(zip(keys,layers))); plot.show(); return
        plot.reset_camera_clipping_range(); pixels,capture=capture_plotter(plot,expected_size=view_size)
        peeling_used=bool(plot.renderer.GetLastRenderingUsedDepthPeeling())
        html_status={'requested':args.html,'status':'NOT_REQUESTED'}
        run=unique_run_id(); basename=f'{args.only}_NMA66C_{args.mode}_{args.palette}_{run}'
        if args.html:
            target=ROOT/'outputs/html/nma66c'/f'{basename}.html'; target.parent.mkdir(parents=True,exist_ok=True)
            try:
                from nma_browser_v57 import export_browser
                html_status=export_browser(target,browser_meshes,browser_labels,entries,counts,camera_position,focal,up,f'MolArch NMA V6.6C | {args.only}')
            except Exception as exc: html_status={'requested':True,'status':'FAILED','error':str(exc)}
        args.chemistry_coverage = chemistry['coverage']
        args.chemistry_status = chemistry['chemistry_status']
        args.excluded_residues = chemistry['excluded_residues']

        final=compose(
            pixels,args.only,args,counts,
            entries,legend,scale
        )
        export=export_image_bundle(final,ROOT/'outputs/figures/nma66c',basename,dpi=600)
        require(export['status']=='PASS_IMAGE_EXPORT','Export failed')
        require(np.array_equal(l,before_l) and np.array_equal(atom_coordinates(atoms),before_p) and np.array_equal(mol.GetConformer().GetPositions(),before_l),'Molecular coordinates changed')
        report_dir=ROOT/'outputs/reports/nma66c'; report_dir.mkdir(parents=True,exist_ok=True)
        def identity(i):
            if i<n: return f'L:{i}:{mol.GetAtomWithIdx(i).GetSymbol()}'
            a=atoms[i-n]; return f'P:{a.chain}:{a.residue_number}:{a.insertion_code}:{a.residue}:{a.name}:{a.serial}'
        edge_file=report_dir/f'{basename}_edges.csv'
        with edge_file.open('x',newline='',encoding='utf-8') as f:
            writer=csv.writer(f); writer.writerow(['layer','endpoint_1','endpoint_2','distance_A','displayed'])
            display_set=set(displayed_edges)
            for kind,i,j in edges: writer.writerow([kind,identity(i),identity(j),f'{np.linalg.norm(xyz[i]-xyz[j]):.6f}',(kind,i,j) in display_set])
        report=dict(status='PASS_NMA66C_RENDER' if html_status['status']!='FAILED' else 'FAIL_NMA66C_HTML',complex=stem,settings=vars(args),source_validation=source_report,anchor_mapping=anchor_report,counts=counts,policy=raw_counts,policy_note='Independent geometric reconstruction; peptide rule is a candidate; exact historical edge identity pending',edge_csv=str(edge_file),edge_sha256=hashlib.sha256(edge_file.read_bytes()).hexdigest(),displayed_edges=len(displayed_edges),interaction_register=entries,surface=surface_report,secondary=secondary_report,camera=camera,capture=capture,export=export,graphics=dict(ssao_requested=args.ssao,pbr_requested=args.pbr,ssao_effect_verified=False,depth_peeling_requested=args.depth_peeling,depth_peeling_used=peeling_used,aa=args.aa,lights=3),html=html_status,static_status='PASS_IMAGE_EXPORT',coordinate_displacement_A=0.,visual_acceptance=False,publication_ready=False,protonation_validated=False,topology_independently_validated=False)
        report['chemistry'] = chemistry
        report['input_hashes'] = input_hashes
        report['source_files_modified'] = False
        report['chemical_display_policy'] = args.display
        report['steric_overlap_evaluation'] = (
            'NOT_INTEGRATED_IN_V66C'
        )
        report['ligand_bond_orders'] = [
            {
                'begin': b.GetBeginAtomIdx(),
                'end': b.GetEndAtomIdx(),
                'order': b.GetBondTypeAsDouble(),
                'aromatic': b.GetIsAromatic(),
            }
            for b in mol.GetBonds()
        ]

        require(
            input_hashes == {
                'protein': hashlib.sha256(
                    Path(protein_path).read_bytes()
                ).hexdigest(),
                'ligand': hashlib.sha256(
                    Path(ligand_path).read_bytes()
                ).hexdigest(),
            },
            'Source molecular files changed'
        )

        path=report_dir/f'{basename}.json'; write_json_report(path,report); write_json_report(report_dir/f'{args.only}_NMA66C_latest.json',report)
        print(json.dumps(dict(status=report['status'],counts=counts,surface=surface_report,graphics=report['graphics'],html=html_status,report=str(path),png=export['png']['path'],tiff=export['tiff']['path']),indent=2))
        require(html_status['status']!='FAILED','HTML export failed; static outputs preserved; inspect report')
    finally: plot.close()


if __name__=='__main__': main()
