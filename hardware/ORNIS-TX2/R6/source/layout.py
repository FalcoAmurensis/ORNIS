"""A non-printing, editable placement reference per inlet. Cable paths and gland
bounding envelopes are illustrative. Rebuild after case.py and cut.py.
"""
import json, math
import numpy as np
import cadquery as cq
import case as c
import routes as rw
from scipy.interpolate import CubicSpline
from pathlib import Path
I=c.EDIT
def read(p):return cq.importers.importStep(str(p)).val()
def collar_paths(index,geometry=rw.rf_geometry,sampled_curve=rw.rf_curve):
    ctr,end=geometry(index)
    x=np.asarray(ctr); spans=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    fin=np.array(end)-x[-1]
    v=CubicSpline(spans,x,bc_type=((1,[-1.,0.,0.]),(1,fin/np.linalg.norm(fin))))
    # Exact cubic Bezier spans from the position and derivative at the endpoints.
    edges=[]
    for a,b in zip(spans,spans[1:]):
        d=(b-a)/3.
        points=[v(a),v(a)+v(a,1)*d,v(b)-v(b,1)*d,v(b)]
        edges.append(cq.Edge.makeBezier([cq.Vector(*pt) for pt in points]))
    edges.append(cq.Edge.makeLine(tuple(x[-1]),tuple(end)))
    path=cq.Wire.assembleEdges(edges)
    lead=cq.Workplane('YZ',origin=ctr[0]).circle(.565).sweep(path,isFrenet=True).val()
    assert abs(path.Length()-np.linalg.norm(np.diff(sampled_curve(index,180),axis=0),axis=1).sum())<.02
    assert lead.isValid() and len(lead.Solids())==1
    return lead,path.Length()
def verify_clean(part,target):
    v=sum(abs(s.Volume()) for s in part.intersect(target).Solids())
    assert v<1.e-5,v
    return round(v,7)
def build():
    cables=[collar_paths(k) for k in range(2)]
    antennas=c.aerials()
    stock=['02_lid','03_window_lock']
    common=[(nm,read(I/(nm+'.step'))) for nm in stock]
    common+=list(zip(['04_PC4','05_top_seal_compressed','06_window_seal_compressed'],[c.pane(),c.lidseal(),c.winseal()]))
    common+=list(zip(['07_A_flex_envelope','08_B_flex_envelope','09_A_lead_example','10_B_lead_example'],antennas+[q[0] for q in cables]))
    col=[(.965,.965,.96),(.965,.965,.96),(.34,.61,.71,.28),(.064,.107,.105),(.064,.107,.105),(.0,.48,.39),(.0,.48,.39),(.94,.32,.06),(.94,.32,.06),(.16,.177,.19)]
    out=dict(notes='Reference only. No actual radio connector geometry. Lead is a nominal clearance trajectory before slack. Gland is a keep-out volume. No mounting hardware or board. No print parts beyond 01..03.',
             route_lengths_mm=[round(x[1],3) for x in cables],common_volumes_mm3={})
    for kind in c.PORTS:
        folder=I if kind==c.DEFAULT else c.ROOT/'options'/kind
        suffix='' if kind==c.DEFAULT else '_'+kind
        B=read(folder/('01_body'+suffix+'.step'))
        asm=cq.Assembly(name='ORNIS_TX2_R6_'+kind+'_LAYOUT_NO_PRINT')
        asm.add(B,name='01_body_'+kind,color=cq.Color(.965,.965,.96))
        for j,(nm,s) in enumerate(common+[('11_gland_'+kind+'_envelope',c.dc_fitting(kind))]):
            assert s.isValid() and len(s.Solids())==1,nm
            asm.add(s,name=nm,color=cq.Color(*col[j]))
        for j,(line,length) in enumerate(cables):
            out['common_volumes_mm3'][kind+'_wire_wall_'+str(j)]=verify_clean(line,B)
            out['common_volumes_mm3'][kind+'_wire_lid_'+str(j)]=verify_clean(line,common[0][1])
        f=folder/('REF_R6_'+kind+'_layout.step')
        asm.export(str(f))
        q=read(f)
        assert q.isValid() and len(q.Solids())==11,(kind,q.isValid(),len(q.Solids()))
        print(kind,'11 reference solids checked')
    (I/'layout_checks.json').write_text(json.dumps(out,indent=2),encoding='utf8')
if __name__=='__main__':build()

