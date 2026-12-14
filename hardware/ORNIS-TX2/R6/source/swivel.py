"""Optional on-board swivel dipoles instead of wall film. Same case. Evaluate an
envelope, not a vendor CAD part. No guarantee of actual pivot, friction or radio fit.
Run from scratch after survey.py and case.py. Coordinates in mm.
"""
import math,json
from pathlib import Path
import case as c
from routes import paths
import numpy as np
cq=c.cq
Y=[-64.5125,-48.0125]
Z=36.0704
HUB=114.1
BASE=88.
PITCH=[47.,-15.]
ARM=57.
def loc(i,a=None,hub=HUB):
    th=math.radians(PITCH[i] if a is None else a)
    return np.array([hub,Y[i],Z]),np.array([0,math.cos(th),math.sin(th)])
def shell(index,r=5.5,hub=HUB,base=BASE):
    O,v=loc(index,hub=hub)
    axis=cq.Solid.makeCylinder(r,hub-base,(base,Y[index],Z),(1,0,0))
    head=cq.Solid.makeSphere(r,tuple(O),angleDegrees1=-90)
    body=cq.Solid.makeCylinder(r,ARM,tuple(O),tuple(v))
    return axis.fuse(head,body).clean()
def read(p):return cq.importers.importStep(str(p)).val()
def main():
    body,roof,lock=[read(c.EDIT/(n+'.step')) for n in ['01_body','02_lid','03_window_lock']]
    stock=json.loads(Path('tmp/P2771_DevKit_3D_CAD_STEP_model/parts.json').read_text())
    for i,y in zip([1154,1155],Y):
        q=stock[i][2]
        assert math.isclose(q[4]-90,92.0875,abs_tol=.00011)
        assert math.isclose(90-(q[0]+q[3])/2,y,abs_tol=.00011) and math.isclose((q[2]+q[5])/2+10.5,Z,abs_tol=.00011)
    assert all(q[4]-90<87.8 for i,n,q,_ in stock if i not in (1154,1155) and q[0]<170 and q[3]>70 and q[5]+10.5>13.75)
    ds=[shell(j) for j in range(2)]
    rod_points=[loc(k)[0]+ARM*loc(k)[1] for k in range(2)]
    v={}
    def clean(n,a,b):
        vv=sum(abs(s.Volume()) for s in a.intersect(b).Solids())
        assert vv<1.e-5,(n,vv)
        v[n]=round(vv,7)
    dcboot=cq.Solid.makeCylinder(5.9,24.,(85.15,-77.1625,31.1704),(1,0,0))
    for j,a in enumerate(ds):
        assert a.isValid() and len(a.Solids())==1
        clean('case'+str(j),a,body);clean('roof'+str(j),a,roof)
        clean('boot'+str(j),a,dcboot)
        for kind in c.PORTS:clean('gland'+kind+str(j),a,c.dc_fitting(kind))
    clean('swivel_pair',*ds)
    # Entire entry corridor B and dropped lid corridor R. Conservative sphere bounds on the end.
    # Accommodate +/-0.65 XY and +0.75 Z play, different engagement depths and +/-1 degree tilt.
    # Front tip is above Z80 but clear of the inner sloping roof between the transverse ribs.
    # Construct conservative segmented AABBs over all hub positions, with spherical ends.
    from harness import dense
    cable=dense(paths(96)[0],step=.12)
    margins=[]
    for j in range(2):
        aa=PITCH[j]+np.linspace(-1,1,9)
        vec=np.array([loc(j,ang)[1] for ang in aa])
        pts=[]
        for start,stop in [(0,12),(12,30),(30,46),(46,57)]:
            lo=np.minimum(vec*start,vec*stop).min(axis=0)+[112.,Y[j],Z]-[6.15,6.15,5.5]
            hi=np.maximum(vec*start,vec*stop).max(axis=0)+[119.,Y[j],Z]+[6.15,6.15,6.25]
            # y,z are monotone in the specified angular bands.
            pts.append(c.box(*((lo+hi)/2.),*(hi-lo)))
        pts.append(c.box(106,Y[j],36.5,40,13,13))
        clean('lid_angular_range_'+str(j),c.together(pts),roof)
        # Up through the body only. A horizontal projection covers every insertion height.
        b=c.together(pts).BoundingBox()
        clean('drop_'+str(j),c.box((b.xmin+b.xmax)/2,(b.ymin+b.ymax)/2,113,b.xlen,b.ylen,180),body)
        # Distance lower bound over a continuous axial range using an extended rectangular slab.
        # The DC cable is on the +X side. Clamp X to the hinge range, project in YZ onto the entire arm line.
        m=[]
        from harness import cylinder
        for d in vec:
            dv=cable-np.array([0,Y[j],Z])
            t=np.clip(dv@d,0,ARM)
            gap=dv-np.outer(t,d);gap[:,0]-=np.clip(dv[:,0],112,119)
            gap1=np.linalg.norm(gap,axis=1).min()-5.5
            gap2=cylinder(cable,[87.9,Y[j],Z],[119,Y[j],Z],5.5)
            m.append(min(gap1,gap2)-2.5-.09-.025)
        assert min(m)>0
        margins.append(round(float(min(m)),3))
    # Rear arm falls away from the other axis. The closest point on RF2 is its hub.
    spacing=16.50*math.sin(math.radians(PITCH[0]-1))-11.
    assert spacing>0.
    folder=c.ROOT/'options'/'RP'
    folder.mkdir(exist_ok=True,parents=True)
    asm=cq.Assembly(name='R6_RF_ALT_M12_REFERENCE')
    for nm,part in [('01_body',body),('02_lid',roof),('03_lock',lock),('04_PC',c.pane()),('05_seal',c.lidseal()),('06_seal',c.winseal()),('07_front_pivot_envelope',ds[0]),('08_rear_pivot_envelope',ds[1])]:
        asm.add(part,name=nm,color=cq.Color(*((.95,.95,.96) if nm[:2]<'04' else (.2,.65,.75,.3) if nm[:2]=='04' else (.08,.13,.15))))
    target=folder/'REF_R6_RP_inboard.step'
    asm.export(str(target))
    check=read(target)
    assert len(check.Solids())==8 and check.isValid()
    out=dict(reference='https://docs.rs-online.com/3ac1/A700000006946616.pdf#page=2',candidate='2x TE Linx ANT-DB1-LCD-RPS if RP-SMA jack with pin on the actual assembly',nominal_pivot_mm=[[HUB,y,Z] for y in Y],arm_mm=ARM,ends_mm=[np.round(p,3).tolist() for p in rod_points],hub_X_band_mm=[112.,119.],connector_start_X_assumed=88.,diameter_envelope_mm=11.,tilt_deg_from_rearward=PITCH,tilt_band_deg=1.,nominal_tip_axis_distance_mm=round(math.dist(*rod_points),3),inter_arm_gap_bound_mm=round(spacing,3),estimated_DC_route_clearance_mm=margins,common_volumes_mm3=v,limits='Only final folded position and vertical insertion with DC unplugged. Match the actual connector centre contact, hinge position, retention, terminal and cable boot before use. No physical insertion, angular retention, dynamic, RF or temperature test.')
    (c.EDIT/'optional_swivel.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('Swivels',len(v),'gap',spacing,'DC margins',margins,'tips',out['ends_mm'])
if __name__=='__main__':main()

