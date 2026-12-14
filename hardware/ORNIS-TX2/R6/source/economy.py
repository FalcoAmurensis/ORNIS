"""Optional low-cost TE 2108792-1 flexible antenna arrangement in the common enclosure.
Run from the new build directory after case.py and survey.py. Do not print the assembly.
"""
import numpy as np, json, math
import cadquery as cq
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
import case as c
import harness as h
import routes as rw
import layout as l

A_Y=-23.5
A_Z=65.
B_X=-40.
B_Z=64.
def geom(k):
    if k==0:
        return [[-34.5,35.9,36.65],[-43.,35.9,36.75],[-52.79,30.38,37.92],[-63.19,19.25,39.4],[-75.17,4.03,40.98],[-86.2,-9.86,41.2],[-93.08,-20.29,45.82],[-95.05,A_Y-.59,55]],[-95.05,A_Y-.59,A_Z-5.]
    return [[-34.5,41.55,36.65],[-43.,41.6,36.85],[-55,45.6,39],[-60,56,43.5],[-56,68,45.3],[-45,78,43],[-40.5,88,41],[B_X-.59,99,44],[B_X-.59,104.05,54]], [B_X-.59,104.05,B_Z-5.]
def curve(k,n=150):
    q,last=geom(k);xyz=np.array(q)
    t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    fin=last-xyz[-1]
    s=CubicSpline(t,xyz,bc_type=((1,[-1.,0.,0.]),(1,fin/np.linalg.norm(fin))))
    return np.vstack([s(np.linspace(0,t[-1],9*n+1)),last])
def aerials():
    # Product outline 40 x 10. Width and height tolerances are checked in a larger volume.
    shell1=c.box(-95.94,A_Y,A_Z,.12,40,10)
    shell2=c.box(B_X,104.94,B_Z,40,.12,10)
    return [shell1.fuse(c.box(-95,A_Y-.59,A_Z-2,2,5,6)).clean(),
            shell2.fuse(c.box(B_X-.59,104.,B_Z-2.,5,2,6)).clean()]
def envelopes():
    return [c.box(-94.9,A_Y,A_Z,2.2,42,12),c.box(B_X,103.9,B_Z,42,2.2,12)]
def bbox(j):
    b=j.BoundingBox()
    return np.array([[b.xmin,b.ymin,b.zmin],[b.xmax,b.ymax,b.zmax]])
def mindist(u,v):
    return float(np.linalg.norm(np.maximum(0,np.maximum(u[0]-v[1],v[0]-u[1]))))
def build():
    target=c.ROOT/'options'/'TE'
    target.mkdir(parents=True,exist_ok=True)
    body,lid,lock=[l.read(c.EDIT/(n+'.step')) for n in ['01_body','02_lid','03_window_lock']]
    ctr=[[-96.,A_Y,A_Z],[B_X,105.,B_Z]]
    out=dict(antenna='TE 2108792-1, 40 x 10 mm, MHF I, two required instead of Molex or Linx',
             centres_mm=ctr,centre_separation_mm=round(math.dist(*ctr),3),
             guide_offset_from_Molex_mm=[[0.,A_Y-rw.A_Y,A_Z-rw.A_Z],[B_X-rw.B_X,0.,B_Z-rw.B_Z]],
             lead='C-C-2108792. B = 120 nominal and W = 10. Budget 110 mm edge to plug minus 3 mm length tolerance = 107 mm before slack. Exit modelled 19.41 mm from left edge. Verify stock.',
             assumptions='No actual cables or terminals measured. First five millimetres of each launch excluded against four simplified module bounds. Check length, bends, excess lead, orientation, fan lead, access and antenna isolation before bonding.',
             keepout='TE datasheet p4, screen for conductive parts only. Extended both sides of each axis by 10 mm, 18 mm from inside wall. Plastic wall and dielectric features excluded. Own feed lead exempt.',
             common_volumes_mm3={},paths={})
    C=out['common_volumes_mm3']
    N=['TE_A','TE_B']
    cables=[];dense=[]
    panels=envelopes()
    # More conservative than the 10/5 mm opposite margins and 15 mm above the substrate.
    volume=[c.box(-87.,A_Y,A_Z,18,60,30),c.box(B_X,96.,B_Z,60,18,30)]
    mount_specs=[]
    for k,(v,p) in enumerate(zip(volume,panels)):
        name=N[k]
        lead,L=l.collar_paths(k,geom,curve)
        cables.append(lead)
        ar=curve(k,160)
        pts=h.dense(ar);dense.append(pts)
        path=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        d={}
        def keep(label,value):
            assert value>0,(label,value)
            d[label]=round(float(value),3)
        keep('route_length_mm',L)
        keep('spare_of_107_mm',107.-L)
        keep('estimated_minimum_bend_radius_mm',h.radius(ar))
        keep('cable_to_wall_mm',h.housing(pts)-.645)
        keep('cable_to_board_mm',min(h.aabb(pts[path>5.] if j in [1111,1112,1109,1134] else pts,b)-.645 for j,b in h.boxes.items()))
        keep('cable_to_lid_foot_mm',min(h.aabb(pts,bbox(foot))-.645 for foot in c.keepers()))
        keep('cable_to_switch_access_mm',h.cylinder(pts,[-78.0125,27.7375,31.7466],[-78.0125,27.7375,130],6.5)-.645)
        keep('conductor_zone_to_board_bounds_mm',min(mindist(bbox(v),b) for b in h.boxes.values()))
        keep('conductor_zone_to_DC_cable_mm',h.aabb(h.dense(rw.paths(100)[0]),bbox(v))-2.58)
        keep('pad_envelope_to_board_bounds_mm',min(mindist(bbox(p),b) for b in h.boxes.values()))
        # Keep-out stays clear of placement play in the original carrier assembly.
        bb=bbox(v)+np.array([[-.65,-.65,-.75],[.65,.65,.75]])
        keep('conductor_zone_to_board_with_play_mm',min(mindist(bb,b) for b in h.boxes.values()))
        keep('cable_to_DC_mm',cKDTree(pts).query(h.dense(rw.paths(100)[0]))[0].min()-2.5-.565-.16)
        for thing,what in [(body,'body'),(lid,'cover')]:
            C[name+'_'+what+'_pad']=l.verify_clean(p,thing)
            C[name+'_'+what+'_cable']=l.verify_clean(lead,thing)
        for port in c.PORTS:
            gland=c.dc_fitting(port)
            C[name+'_zone_to_'+port]=l.verify_clean(v,gland)
        for j,(x,y) in enumerate(c.TOP_HOLES+c.ANCHORS):
            C[name+'_zone_hardware_'+str(j)]=l.verify_clean(v,c.cyl(x,y,68.5 if j<4 else -8,94.15 if j<4 else 12,10))
        out['paths'][name]=d
        mount_specs.append(dict(centre=ctr[k],keepout=bbox(v).tolist(),feed_edge=geom(k)[1]))
    for j in range(2):
        C[N[j]+'_other_lead']=l.verify_clean(volume[j],cables[1-j])
    C['coax_pair']=l.verify_clean(*cables)
    C['zones_separation']=l.verify_clean(*volume)
    dist=cKDTree(dense[0]).query(dense[1])[0].min()-1.13-.16
    assert dist>0
    out['mounting_mm']=mount_specs;out['minimum_coax_separation_mm']=round(float(dist),3)
    asm=cq.Assembly(name='ORNIS_R6_TE_2108792_1_NO_PRINT')
    for n,s in zip(['01_body','02_lid','03_lock'],[body,lid,lock]):
        asm.add(s,name=n,color=cq.Color(.965,.965,.96))
    asm.add(c.pane(),name='04_clear',color=cq.Color(.4,.66,.74,.27))
    for n,s in zip(['05_lid_seal','06_window_seal'],[c.lidseal(),c.winseal()]):
        asm.add(s,name=n,color=cq.Color(.05,.12,.15))
    for n,s,t in zip(N,aerials(),cables):
        asm.add(s,name=n+'_flex',color=cq.Color(1.,.43,.03))
        asm.add(t,name=n+'_coax',color=cq.Color(.001,.5,.4))
    asm.add(c.dc_fitting(),name='M12_envelope',color=cq.Color(.18,.18,.18))
    f=target/'REF_R6_TE_2108792_1.step'
    asm.export(str(f))
    q=l.read(f)
    assert q.isValid() and len(q.Solids())==11
    (c.EDIT/'optional_TE.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(out['paths'],len(C),'intersections and 11 layout solids tested')
if __name__=='__main__':build()
