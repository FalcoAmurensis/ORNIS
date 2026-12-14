"""Check the example cable layout against P2771 component bounds, the housing and other cables.
Run after survey.py. Flexible paths are sampled conservatively for spacing, not a bend stiffness study.
"""
import math, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from itertools import combinations
from routes import paths
from case import EDIT
p=Path("tmp/P2771_DevKit_3D_CAD_STEP_model/parts.json")
inventory=json.loads(p.read_text())
NAMES=['DC','RF_A','RF_B'];R=[2.5,.565,.565]
def dense(a,step=.14):
    q=[]
    for u,v in zip(a,a[1:]):
        q.extend(np.linspace(u,v,int(math.ceil(math.dist(u,v)/step)),endpoint=False))
    return np.array(q+[a[-1]])
def radius(a):
    v=np.diff(a,axis=0)
    L=np.linalg.norm(v,axis=1)
    assert L.min()>1e-6
    s=np.linalg.norm(np.cross(v[1:],v[:-1]),axis=1)
    return float((L[1:]*L[:-1]*np.linalg.norm(v[1:]+v[:-1],axis=1)/np.maximum(2*s,1e-15)).min())
def bd(x):
    a,b,d,e,f,g=x
    return np.array([[b-90,90-e,d+10.5],[f-90,90-a,g+10.5]])
boxes={i:bd(v) for i,_,v,_ in inventory}
def aabb(t,b):
    return np.linalg.norm(np.maximum(0,np.maximum(t-b[1],b[0]-t)),axis=1).min()
def cylinder(v,c0,c1,r):
    c0=np.array(c0);c1=np.array(c1)
    uv=(c1-c0)/np.linalg.norm(c1-c0)
    d=v-c0;u=d@uv
    ds=np.maximum(np.maximum(-u,u-np.linalg.norm(c1-c0)),0)
    dr=np.maximum(np.linalg.norm(d-np.outer(u,uv),axis=1)-r,0)
    return np.hypot(ds,dr).min()
def housing(t):
    q=np.abs(t[:,:2]-[22,4.5])-[108,90.5]
    d=10-(np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(axis=1),0))
    b=np.minimum(t[:,2]-3.25,80-t[:,2])
    return np.minimum(d,b).min()
def meas(n,x):
    print(n,round(x,2))
    assert x>0,n
    return round(float(x),2)
def run():
    P=paths(160);denseP=[dense(a) for a in P]
    result={'description':'Illustrative cable layout only, mm. Clearances include a conservative sampling deduction. Excludes slack, connector terminations, tolerances and cable restraints.','reference_diameters_mm':list(np.multiply(2.,R)),'paths':{},'min_surface_spacing_mm':{}}
    assert len(boxes)==1160
    from case import keepers, markers, aerials, A_Y,A_Z,B_X,B_Z
    stopboxes=[j.BoundingBox() for j in keepers()]
    panels=[[-96,A_Y,A_Z],[B_X,105,B_Z]]
    result.update(mount_face_centres_XYZ_mm=panels,nominal_centre_distance_mm=round(math.dist(*panels),2),
                  coax='Molex 146153-0150. Nominal 143.3 +/- 2 mm from feed edge to terminal centre (PS-1461530100 E2, p4). Verify current revision.',
                  exclusions='Terminal to first 5 mm at module cutout not in P2771 STEP. Both terminal positions inferred. Check plug, cooler access, extra length, strain relief and supplier minimum bend limit before bonding.')
    def bounds(obj):
        q=obj.BoundingBox()
        return np.array([[q.xmin,q.ymin,q.zmin],[q.xmax,q.ymax,q.zmax]])
    for j,panel in enumerate(aerials()):
        pp=bounds(panel)
        dist,part=min((np.linalg.norm(np.maximum(0,np.maximum(pp[0]-b[1],b[0]-pp[1]))),k) for k,b in boxes.items())
        result.setdefault('antenna_stock_bbox_separation_mm',{})[NAMES[j+1]]=dict(gap=meas('RF region '+str(j),dist),part=part)
    for i,(key,path,pts,r) in enumerate(zip(NAMES,P,denseP,R)):
        L=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        rho=radius(path)
        print(key,'length, bend r',round(L,2),round(rho,2))
        assert rho>=([21.48,10.9,8.3][i])
        postgap=min(aabb(pts,np.array([[j.xmin,j.ymin,j.zmin],[j.xmax,j.ymax,j.zmax]]))-r-.08 for j in stopboxes)
        # First five millimetres in the module exit are not represented by the simplified AABBs.
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        bds={k:aabb(pts[arc>5] if i and k in [1111,1112,1109,1134] else pts,bb)-r-.08 for k,bb in boxes.items()}
        out=dict(routed_centerline_mm=round(float(L),2),min_bend_radius_approx_mm=round(float(rho),2))
        if i:
            out['spare_nominal_mm']=meas(key+' nominal spare',143.3-L)
            out['spare_minimum_cable_mm']=meas(key+' short-case spare',141.3-L)
            out['switch_access_mm']=meas(key+' to 13mm S4 opening',cylinder(pts,[-78.0125,27.7375,31.7466],[-78.0125,27.7375,130],6.5)-r-.08)
        out['marker_clearance_mm']=meas(key+' to antenna guides',min(aabb(pts,bounds(box)) for box in markers())-r-.08)
        out['lid_keeper_clearance_mm']=meas(key+' to lid feet',postgap)
        out['board_clearance_mm']=meas(key+' to PCB components',min(bds.values()))
        out['wall_clearance_mm']=meas(key+' to shell',housing(pts)-r-.08)
        # Clear of preinstalled rear gland, locknut and both side connectors other than its own plug.
        if i!=0:
            gap=min(cylinder(pts,[107,91,33],[107,105,33],12.5),
                cylinder(pts,[107,97,33],[107,105,33],21))
            out['gland_clearance_mm']=meas(key+' to power gland',gap-r-.08)
        if i:
            out['dc_plug_clearance_mm']=meas(key+' to DC plug',cylinder(pts,[85.15,-77.1625,31.1704],[109.15,-77.1625,31.1704],5.9)-r-.08)
        else:
            out['other_post_clearance_mm']=meas(key+' to stock RF posts',min(cylinder(pts,[75.5,y,36.0704],[92.1,y,36.0704],5.25) for y in [-64.5125,-48.0125])-r-.08)
            out['length_to_K25_thread_mm']=round(float(L-9.),2)
        result['paths'][key]=out
    for i,j in combinations(range(3),2):
        # The sample spacing is <=0.14. Deduct 0.16 total for nearest-sample and chord effects.
        z=cKDTree(denseP[i]).query(denseP[j])[0].min()-R[i]-R[j]-.16
        key=NAMES[i]+'_'+NAMES[j]
        result['min_surface_spacing_mm'][key]=meas(key,z)
    (EDIT/'routes.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':run()
