"""P2771 C02 stock carrier, base plate, feet and fasteners. Run after survey.py.
The camera and U.FL terminal locations are approximations.
"""
import case as c, json, numpy as np
from pathlib import Path
import math
cq=c.cq
d=Path('tmp/P2771_DevKit_3D_CAD_STEP_model')
def imp(path):return cq.importers.importStep(str(path)).val()
B,R,K=[imp(k) for k in sorted(c.EDIT.glob('0*.step'))[:3]]
asm=imp(c.EDIT/'ORNIS_TX2_Field_R6.step')
assert len(asm.Solids())==6 and asm.isValid()
for obj in [B,R,K]:assert obj.isValid() and len(obj.Solids())==1
P=c.pane();S=c.winseal();L=c.lidseal()
vals={}
def check(n,a,b=B):
    v=sum(abs(s.Volume()) for s in a.intersect(b).Solids())
    vals[n]=round(v,6)
    if abs(v)>1e-5:print('interference',n,round(v,6),flush=True)
def get_part(i):
    return cq.Shape.importBrep(str(d/f'{i}.brep')).translate((-90,-90,c.PLATE)).rotate((0,0,0),(0,0,1),-90)
data=json.loads((d/'parts.json').read_text())
def bb(b):
    x,y,z,X,Y,Z=b
    return np.array([[y-90,90-X,z+c.PLATE],[Y-90,90-x,Z+c.PLATE]])
def solid(b):
    if (b[1]-b[0]).min()<=0:b=b+np.array([[-.0001]*3,[.0001]*3])
    return c.box(*b.mean(axis=0),*(b[1]-b[0]))
boxes={i:bb(q) for i,n,q,_ in data}
assert len(boxes)==1160
plate=get_part(0)
pcb=get_part(5)
circles=set()
for face in pcb.Faces():
    if face.geomType()=='CYLINDER':
        ax=face._geomAdaptor().Cylinder()
        if abs(ax.Radius()*2-3.95)<.0001:circles.add(tuple(round(k,4) for k in ax.Location().Coord()[:2]))
assert circles==set(c.PCB_HOLES)
off=c.PLATE-3.0046
for i in (0,1,2,3,4,5,27,63,1139,1150,1151,1152,1153,1154,1155,1156,1157,1158,1159):
    check('stock_'+str(i),get_part(i))

# Seat and lift the entire stock assembly vertically. Includes translation clearance of the lower stops.
pads=c.cradle()
stop_boxes=[s.BoundingBox() for s in c.keepers()]
def grow(q,xy=.65,up=.75):
    return q+np.array([[-xy,-xy,0],[xy,xy,up]])
def sweep(q,xy=.65):
    b=grow(q,xy);b[1,2]=200
    return solid(b)
def touch(q,b):
    return np.all(np.minimum(q[1],[b.xmax,b.ymax,b.zmax])-np.maximum(q[0],[b.xmin,b.ymin,b.zmin])>0)
zmax=max(v[1,2] for v in boxes.values())
assert abs(zmax-61.3444)<1e-3
check('plate_and_guides',sweep(boxes[0]))
for i in range(1150,1154):check('foot_sweep_'+str(i),sweep(boxes[i]))
# All other components are tested against the top of the ledges, the guide tabs and the keeper posts.
upper=[]
for i,q in boxes.items():
    b=grow(q)
    if any(touch(b,stop) for stop in stop_boxes):
        check('keeper_contact_'+str(i),solid(b),R)
    if i==0 or i in range(1150,1154):continue
    if min(b[0,0],b[0,1])>=-86.3 and max(b[1,0],b[1,1])<=86.3 and b[0,2]>16.55:upper.append(b)
    else:check('projection_'+str(i),sweep(q))
a=np.stack(upper)
prism=np.array([a[:,0,:].min(axis=0),a[:,1,:].max(axis=0)])
check('interior_sweep',sweep(prism,0))
check('interior_lid',solid(prism),R)
for i,k in enumerate(c.keepers()):check('keeper_play_'+str(i),k,c.box(0,0,11.875,181.3,181.3,2.75))
# Verify the actual switch dimensions and access from above without the cover.
sw=get_part(303)
sx,sy,sz=-78.0125,27.7375,31.7466
assert abs(sw.BoundingBox().zmax-sz)<.0001
check('access_switch',c.cyl(sx,sy,sz,125,13.0))
for i,q in boxes.items():
    if i==303 or q[1,2]<sz:continue
    if np.linalg.norm(np.maximum(np.maximum(q[0,:2]-[sx,sy],0),[sx,sy]-q[1,:2]))<=6.5:
        check('switch_neighbor_'+str(i),c.cyl(sx,sy,sz,125,13.0),get_part(i))
rf=c.aerials()
for kind,dia in c.PORTS.items():
    gland=c.dc_fitting(kind)
    body=B if kind==c.DEFAULT else imp(c.ROOT/'options'/kind/('01_body_'+kind+'.step'))
    check('power_gland_'+kind,gland,body)
    check('gland_lid_'+kind,gland,R)
    for i,w in boxes.items():
        if w[1,0]>=85 and w[1,1]>89:check('gland_sweep_'+kind+'_'+str(i),sweep(w),gland)
    for i,panel in enumerate(rf):
        check('wall_seat_'+kind+'_'+str(i),panel,body)
        check('rf_keepout_'+kind+'_'+str(i),panel,gland)
for i,panel in enumerate(rf):
    check('RF_to_lid_'+str(i),panel,R)
    check('RF_to_plate_'+str(i),panel,sweep(boxes[0]))
    # Loaded insulating panel (4x6 local solder zone) plus backing surface
    check('RF_to_orig_'+str(i),panel,solid(prism))
    check('RF_to_button_'+str(i),panel,c.cyl(sx,sy,sz,126,13))
    check('RF_to_cooling_'+str(i),panel,get_part(1134))
    # Shield free of stock components when uninstalled, dimensions also checked via harness.py.
check('RF_A_vs_B',rf[0],rf[1])
# Lid lift/stock cradle clearance against all other power bore versions follows from removal only.
check('camera_estimate',c.box(-18,-75,c.LENS_Z,15,17,18))
check('camera_sweep',c.box(-18,-75,100,16.3,18.3,149))
def field(x0,y0,z0):
    def rim(dist):return cq.Workplane('XZ',origin=(x0,y0-dist,z0)).rect(2*dist*math.tan(math.radians(40)),2*dist*math.tan(math.radians(27))).val()
    return cq.Solid.makeLoft([rim(.1),rim(63)],True)
for i,(dx,dy,dz) in enumerate([(0,0,0),(-.65,.65,0),(.65,.65,.75)]):
    for nm,obj in [('body',B),('lock',K),('roof',R),('seal',S)]:check(f'FOV_80x54_{i}_{nm}',field(-18+dx,-79+dy,c.LENS_Z+dz),obj)
def bearing(pad,shape,xyz):
    actual=pad.translate(tuple(.05*v for v in xyz)).intersect(shape).Volume()/.05
    expected=pad.Volume()/2.25
    assert abs(actual-expected)<.25,(actual,expected)
    return round(actual,2)
contact=dict(window=[bearing(S,B,(0,1,0)),bearing(S,P,(0,-1,0))],lid=[bearing(L,B,(0,0,-1)),bearing(L,R,(0,0,1))])
assert max(vals.values())<1e-5
out=dict(reference='https://developer.nvidia.com/downloads/jetson-tx2-developer-kit-p2771-3d-cad-step-model',source='P2771_DevKit_3D_CAD_STEP_model.stp',
    sha256='cd3cd864267b78b7b4a4ade1810ed7408be923214440be779cce8c4d66b2331c',transform=['Y - 90','90 - X','Z + 10.5'],
    retained_items=len(boxes),carrier_holes_XY_mm=sorted(circles),bore_diameter_mm=3.95,plate_size_mm=[180,180,2.5],feet_bottom_Z_mm=5.42,board_bottom_Z_mm=round(c.PCB,4),highest_Z_mm=round(zmax,4),
    S4_XYZ_mm=[sx,sy,sz],min_lid_reference_clearance_mm=round(80-zmax,4),seal_contact_mm2=contact,common_volumes_mm3=vals,
    scope='Stock C02 reference. Lens, RF terminal position and cable assumptions require physical verification. FOV 80 x 54 deg from (-18,-79,39.4954). No physical tests of fit, seal force, temperature, radio or liquid ingress.')
(c.EDIT/'P2771-fit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('Passed',len(vals),'volume checks. Seal contact',contact)
