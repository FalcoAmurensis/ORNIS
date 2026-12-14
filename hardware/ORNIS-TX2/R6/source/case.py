"""ORNIS TX2 / FIELD R6. Top entry, original stock assembly. Millimetres.
X right as seen from the camera window, Y rearward, Z up. All material dimensions after finishing.
Four blind M3 x 0.5 threads are tapped in the body after printing.
"""
from pathlib import Path
from math import sin, cos, pi, sqrt
import cadquery as cq
import numpy as np
import trimesh as tm
import json, sys
from itertools import combinations
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
S=ROOT/'print'
EDIT=ROOT/'cad'
TEST=ROOT/'fit'


H=80.
PLATE=10.5
RISE=PLATE-3.0046
PCB=PLATE+13.9954
LENS_Z=32.+RISE
AP_Z=39.5
PANEL_X=-18.
PANEL_W=110.
PANEL_T=4.
PANEL_H=66.
PANEL_BOTTOM=6.5
YFACE=-112.
GAP=2.25
GLASS_FRONT=YFACE-.25-PANEL_T
from routes import A_Y,A_Z,B_X,B_Z
FLOOR=3.25
SKIN=3.25
PORTS={'M12':12.30, 'M16':16.30, 'K25':25.30}
DEFAULT='M12'
def aerials():
    # Film + local solder space. 34.9 x 9 with central cable exit on the long edge.
    a=box(-95.95,A_Y,A_Z,.10,9,34.9)
    b=box(B_X,104.95,B_Z,34.9,.10,9)
    return [a.fuse(box(-95.,A_Y+1.85,A_Z,2,5.3,4)).clean(),
            b.fuse(box(B_X,104.,B_Z-1.85,4,2,5.3)).clean()]
def markers():
    # Two pairs of raised end fences, centre opening for feed. Smooth unbroken substrate.
    # 40x14 keep-clear, dot at rear outer corner distinguishes A (one) from B (two).
    t=[]
    for sign in [-1,1]:
        t.append(box(-95.4,A_Y,A_Z+sign*21.,1.8,14.0,2,.78,'X'))
        t.append(box(B_X+sign*21.,104.4,B_Z,2,1.8,14.,.78,'Y'))
        for end in [-1,1]:
            t.append(box(-95.4,A_Y+sign*7.9,A_Z+end*16.,1.8,1.8,10.6,.78,'X'))
            t.append(box(B_X+end*16.,104.4,B_Z+sign*7.9,10.6,1.8,1.8,.78,'Y'))
        # Open-ended troughs, 3.2 clear, no interference fit and no ties.
        t.append(box(-94.9,A_Y+17.,A_Z+sign*2.65,2.8,6.5,2.1,.8,'X'))
        t.append(box(B_X+sign*2.65,103.9,B_Z-9.55,2.1,2.8,3.3,.85,'Y'))
    t.append(box(-95.4,A_Y-12.2,A_Z+16.,1.8,3,3,1.45,'X'))
    for x in [-1,1]:
        t.append(box(B_X+13+x*2.5,104.4,B_Z+12.1,3,1.8,3,1.45,'Y'))
    return t
def dc_fitting(kind=DEFAULT):
    # Maximal space claims including O-ring, locknut and body. Nominal threaded section.
    ext,thread,free,diam,nut={'M12':(21,9,20,12,20),'M16':(25,9,24,16,25),'K25':(20,18,46,25,42)}[kind]
    return ycyl(107,33,109,109+ext,free).fuse(ycyl(107,33,109-thread,109.5,diam),
           ycyl(107,33,97 if kind=='K25' else 100,105,nut)).clean()

GLAND_X=107.
GLAND_Z=33.
PCB_HOLES=[(-80.0125,-78.7425),(52.0675,-78.7425),(-80.0125,78.7375),(74.9075,78.7375)]
TOP_HOLES=[(x,y) for x in (-83.,127.) for y in (-107.5,116.5)]
ANCHORS=[(x,y) for x in (-118.,162.) for y in (-65.,65.)]
M3=3.65
PILOT=2.5
DEPTH=11.5
AF=2.
def box(x,y,z,dx,dy,dz,r=0,axis='Z'):
    a=cq.Workplane('XY').box(dx,dy,dz)
    if r:a=a.edges('|'+axis).fillet(r)
    return a.val().translate((x,y,z))
def slab(x,y,b,t,w,d,r=0):
    return box(x,y,(b+t)/2,w,d,t-b,r)
def cyl(x,y,z0,z1,diam):
    return cq.Solid.makeCylinder(diam/2,z1-z0,(x,y,z0))
def ycyl(x,z,y0,y1,diam):
    return cq.Solid.makeCylinder(diam/2,y1-y0,(x,y0,z),(0,1,0))
def together(parts):
    return cq.Compound.makeCompound(list(parts))
def fuse(obj,others):
    return obj.fuse(*others).clean()
def minus(obj,cutters):
    return obj.cut(together(cutters)).clean()
def fillet(obj,sel,r):
    return cq.Workplane(obj=obj).edges(sel).fillet(r).val()
def bevel(obj,sel,r):
    return cq.Workplane(obj=obj).edges(sel).chamfer(r).val()
def hexagon(x,y,z0,z1,af=AF):
    return (cq.Workplane('XY').polygon(6,2*af/sqrt(3)).extrude(z1-z0).val()
            .rotate((0,0,0),(0,0,1),30).translate((x,y,z0)))

def anchor(x,y):
    return cq.Workplane('XY').center(x,y).slot2D(12,5,90).extrude(15).val().translate((0,0,-1))
def poly_y(points,y,depth):
    return cq.Workplane('XZ',origin=(0,y,0)).polyline(points).close().extrude(depth).val()
def brand():
    # A two-facet swift, recessed into the front face. Geometric lettering, no font dependency.
    px=89
    def bird(coords):
        return poly_y([(px+x*1.23,43+z*1.23) for x,z in coords],-99.1,1.6)
    cuts=[bird([(-17,5),(-5,3),(0,-1.7),(8,5.5),(16,6.7),(3,-2.2),(-1.4,-4.2),(-7,1.1)]),
          bird([(-6,-.3),(-1.5,-5.7),(4.7,-3.1),(.6,-6.6),(-4,-7.6),(-2.9,-6)])]
    # Five characters on a common baseline. O and R contain material islands joined to the wall.
    def letter(i,verts):
        return poly_y([(px-22+i*9.3+x,23+z) for x,z in verts],-99.2,1.3)
    o=box(px-18.65,-100,27,6.7,1.6,8,2.9,'Y').cut(box(px-18.65,-100,27,3.8,3,5.2,1.65,'Y'))
    r=letter(1,[(0,0),(1.45,0),(1.45,3),(3.3,3),(5.3,0),(7,0),(4.8,3.22),(6.12,4.2),(6.12,6.8),(4.8,8),(0,8)])
    r=r.cut(box(px-22+9.3+3.06,-100,28.55,3.22,4,2.15,.55,'Y'))
    n=letter(2,[(0,0),(1.42,0),(1.42,5.5),(5.35,0),(6.7,0),(6.7,8),(5.28,8),(5.28,2.5),(1.35,8),(0,8)])
    i=box(px+9.1,-100,27,1.5,1.6,8)
    s=letter(4,[(6.2,8),(1.35,8),(0,6.7),(0,4.65),(1.25,3.35),(4.5,3.35),(4.95,2.9),(4.95,1.9),(4.4,1.4),(.1,1.4),(.1,0),(5.1,0),(6.4,1.25),(6.4,3.55),(5.2,4.75),(1.95,4.75),(1.45,5.2),(1.45,6.1),(1.95,6.6),(6.2,6.6)])
    return cuts+[o,r,n,i,s]


def yz(points,x,w):
    return cq.Workplane('YZ',origin=(x,0,0)).polyline(points).close().extrude(w).val()
def feet():
    pads=[]
    for x,y in ANCHORS:
        s=1 if x>0 else -1
        u=144 if x>0 else -100
        pads.append(slab(x-8*s,y,0,8,32,26,6))
        for v in [y-8.5,y+8.5]:
            pads.append(poly_y([(u-s,7),(u+15*s,7),(u+15*s,9),(u-s,24)],v+1.7,3.4))
    return pads

def contour(b,t,r):
    return slab(22,4.5,b,t,236+2*r,201+2*r,10+r)
def lidseal():return contour(H-GAP,H,7).cut(contour(H-4,H+1,2))
def lid_groove():return contour(H-GAP,H+2,7.7).cut(contour(H-4,H+3,1.3))
def front_shape(w,h,r,a,b):
    return box(PANEL_X,(a+b)/2,AP_Z,w,b-a,h,r,'Y')
def pane():return front_shape(PANEL_W,PANEL_H,0,GLASS_FRONT,GLASS_FRONT+PANEL_T)
def winseal():return front_shape(98,58,14,YFACE-.25,YFACE+2.).cut(front_shape(88,48,9,-115,-108))
def wingroove():return front_shape(99.4,59.4,14.7,YFACE-1,YFACE+2).cut(front_shape(86.6,46.6,8.3,-115,-108))
def key_y(z):
    return GLASS_FRONT-5.2-(z-PANEL_BOTTOM)/30.
def key():
    # Front plane runs on the two tapered tracks. Rear rails press only the sacrificial margins.
    a=yz([(key_y(6.5),6.5),(GLASS_FRONT,6.5),(GLASS_FRONT,72.5),(key_y(72.5),72.5)],PANEL_X-54.9,109.8)
    a=a.cut(front_shape(90,50,6,-139,-100))
    # Clear the optical surface while the clamping frame travels.
    a=a.cut(box(PANEL_X,GLASS_FRONT+1.,39.5,89.8,3.2,70)).clean()
    a=fuse(a,[slab(PANEL_X,-121.75,71.1,77.3,88,9.5,2.4)])
    return a
def key_at(k,d):return k.translate((0,-min(1.50,d/30),d))
def cheeks():
    out=[]
    for s in [-1,1]:
        u=PANEL_X+s*59.10
        out.append(box(u,-119.0,38.75,6.8,16.,69.5,1.7,'Y'))
        left=PANEL_X+(46.7 if s>0 else -61.7)
        out.append(yz([(-127.5,5.5),(key_y(5.5),5.5),(key_y(73.5),73.5),(-127.5,73.5)],left,15.))
        # Separate sills below each side. The middle of the glazing channel drains to the outside.
        out.append(box(PANEL_X+s*53.,-119.25,4.25,18.,16.5,4.5,1.2,'Y'))
    return out
def cradle():
    p=[]
    # Support on the metal, avoiding the four rubber feet. Center ribs limit bottom flex.
    for x in (-71.5,68.5):
        for y in (-62.,62.):
            p.append(slab(x,y,3.,PLATE,23,23,3))
    for x in (-48.,49.):
        p.append(slab(x,0,3.,PLATE,5,111,2))
    for s in [-1,1]:
        for y in [-55.,55.]:
            p.append(bevel(slab(s*92.9,y,3.,16.5,4.5,24,1.4),'>Z',.8))
        for x in [-42.,42.]:
            p.append(bevel(slab(x,s*92.9,3.,16.5,25,4.5,1.4),'>Z',.8))
    return p
def tray(kind=DEFAULT):
    a=bevel(contour(0,H,4),'<Z',1.)
    flange=bevel(contour(H-14,H,16),'<Z',1.)
    a=fuse(a,[flange,box(-18,-104.5,34,134,15.,68,5,'Y')])
    a=a.cut(contour(FLOOR,H+2,0)).clean()
    a=fuse(a,cradle()+feet()+markers()+cheeks())
    a=a.cut(front_shape(84,44,7,-130,-90)).cut(wingroove()).cut(lid_groove()).clean()
    a=minus(a,[cyl(x,y,H-DEPTH,H+1,PILOT) for x,y in TOP_HOLES]+[anchor(*v) for v in ANCHORS]
        +[ycyl(GLAND_X,GLAND_Z,98,114,PORTS[kind])])
    return minus(a,[i.translate((0,0,4)) for i in brand()])
def roof_z(y):return 91.1-(y+134.)*4.4/262.
def keepers():
    p=[]
    for y in [-90.65,90.65]:
        for x in [-73.,66.]:
            p.append(bevel(slab(x,y,PLATE+3.25,88.5,14.,8.0,1.4),'<Z',.55))
    return p
def roof():
    # Single closed shell. The weather skirt lies outside the face seal.
    a=slab(22,-3,70.5,95,282,262,23)
    top=yz([(-144,0),(140,0),(140,roof_z(140)),(-144,roof_z(-144))],-160,365)
    a=a.intersect(top).clean()
    a=fillet(a,'>Z',1.6)
    # Hollow the skirt and then the underside of the sloping roof.
    a=a.cut(slab(22,-3,60,H,274.4,254.4,19.2))
    void=yz([(-144,H),(140,H),(140,roof_z(140)-SKIN),(-144,roof_z(-144)-SKIN)],-160,365)
    a=a.cut(contour(H-1,H+14,-.4).intersect(void)).clean()
    # Preserve the bearing under the lid perimeter. Vertical feet overhang 3.35 mm of the plate only.
    p=[k.intersect(top) for k in keepers()]
    # Low roof web stiffeners. Full-thickness rim and blind fastener pillars are retained.
    for y in [-59.,4.5,68.]:
        p.append(slab(22,y,roof_z(y)-SKIN-3.3,roof_z(y)-SKIN+.6,237.,2.8,1.2))
    for x in [-40.,84.]:
        rib=yz([(-96,roof_z(-96)-SKIN-3.3),(105,roof_z(105)-SKIN-3.3),
                (105,roof_z(105)-SKIN+.6),(-96,roof_z(-96)-SKIN+.6)],x-1.4,2.8)
        p.append(rib)
    p.extend([cyl(x,y,H,92.,13) for x,y in TOP_HOLES])
    # A stop prevents the wedge escaping with the lid fitted.
    p.append(slab(PANEL_X,-121.5,78.0,89.,66.,9.,2.))
    a=fuse(a,p)
    return minus(a,[cyl(x,y,75,94,M3) for x,y in TOP_HOLES])
def gauge():
    # One universal coupon: M12 + M16 + K25 through 4 mm with 2.50 pilot and M3 clearance.
    a=slab(37,0,0,4,136,53,3)
    a=a.fuse(slab(-19,0,0,14,18,32,3)).clean()
    return minus(a,[cyl(-19,-8,14-DEPTH,15,PILOT),cyl(-19,8,-1,15,M3)]+
               [cyl(x,0,-1,5,PORTS[kind]) for x,kind in zip([5.,36.,77.],PORTS)])
def orient(obj,name):
    if name.startswith('03'):obj=obj.rotate((0,0,0),(1,0,0),90)
    if name.startswith('02'):
        obj=obj.rotate((0,0,0),(1,0,0),180)
        obj=obj.rotate((0,0,0),(1,0,0),np.degrees(np.arctan(4.4/262.)))
    b=obj.BoundingBox()
    return obj.translate((-b.xmin,-b.ymin,-b.zmin))

def package3mf(path,m):
    header='<?xml version="1.0" encoding="UTF-8"?>'
    types='<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    rels='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    verts=''.join(f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x,y,z in m.vertices)
    tri=''.join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a,b,c in m.faces)
    geom=('<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
          '<metadata name="Title">ORNIS '+path.stem+'</metadata><resources>'
          '<basematerials id="1"><base name="White" displaycolor="#FAFAF8FF"/></basematerials>'
          '<object id="2" type="model" pid="1" pindex="0" name="'+path.stem+'">'
          '<mesh><vertices>'+verts+'</vertices><triangles>'+tri+'</triangles></mesh>'
          '</object></resources><build><item objectid="2"/></build></model>')
    with ZipFile(path,'w',ZIP_DEFLATED,compresslevel=7) as f:
        for k,data in [('[Content_Types].xml',types),('_rels/.rels',rels),('3D/3dmodel.model',geom)]:
            f.writestr(k,header+data)
def validate_mesh(m,v):
    import manifold3d as md
    assert m.is_volume and m.is_watertight and m.is_winding_consistent and m.body_count==1
    assert np.bincount(m.edges_unique_inverse.ravel()).min()==2
    assert np.bincount(m.edges_unique_inverse.ravel()).max()==2
    assert np.min(m.area_faces)>1e-9 and m.unique_faces().all()
    assert np.isclose(v,m.volume,rtol=.0004)
    assert abs(m.bounds[0,2])<1e-4
    obj=md.Manifold(md.Mesh(np.asarray(m.vertices,dtype=np.float32),np.asarray(m.faces,dtype=np.uint32)))
    assert obj.status()==md.Error.NoError
    return dict(bounds_mm=np.round(m.extents,3).tolist(),triangles=len(m.faces),volume_cm3=round(m.volume/1000,3),
                closed=True,manifold=True,bodies=m.body_count,min_triangle_mm2=round(float(m.area_faces.min()),8))
def save_mesh(s,n,folder):
    obj=orient(s,n)
    stl=folder/(n+'.stl')
    obj.exportStl(str(stl),tolerance=.015,angularTolerance=.115,relative=False)
    m=tm.load_mesh(stl)
    if np.max(np.abs(m.bounds[0]))>1e-5:
        m.apply_translation(-m.bounds[0])
        m.export(stl)
        m=tm.load_mesh(stl)
    info=validate_mesh(m,s.Volume())
    print(n,info,flush=True)
    if folder==S:
        file=EDIT/(n+'.3mf')
        package3mf(file,m)
        back=tm.load_scene(file).to_geometry()
        validate_mesh(back,s.Volume())
        assert np.allclose(back.bounds,m.bounds,atol=1e-5) and len(back.faces)==len(m.faces)
    return info




def parts():
    return {'01_body':tray(),'02_lid':roof(),'03_window_lock':key(),
            '04_clear_PC_CUT':pane(),'05_lid_seal_CUT':lidseal(),'06_window_seal_CUT':winseal()}
def verify(p):
    stats={}
    def test(n,a,b):
        v=sum(abs(j.Volume()) for j in a.intersect(b).Solids())
        stats[n]=round(v,6)
        if v>=1e-5:print('OVERLAP',n,v,flush=True)
    for (ka,a),(kb,b) in combinations(p.items(),2):test(ka+'__'+kb,a,b)
    B,R,K,P,L,W=p.values()
    for i,(x,y) in enumerate(TOP_HOLES):
        test('screw_clear'+str(i),cyl(x,y,H,92,3),R)
        test('washer_seat'+str(i),cyl(x,y,92,92.5,7),R)
        test('button_head'+str(i),cyl(x,y,92.5,94.15,5.7),R)
        test('driver'+str(i),cyl(x,y,92,160,8),R)
        test('pilot_'+str(i),cyl(x,y,H-DEPTH,H,PILOT),B)
        test('bolt_to_seal'+str(i),cyl(x,y,H-DEPTH,H+2,3),L)
        annulus=cyl(x,y,H-DEPTH,H,7.5).cut(cyl(x,y,H-12,H+1,PILOT))
        assert abs(annulus.cut(B).Volume())<1e-5,i
        assert abs(cyl(x,y,H-14,H-DEPTH,4).cut(B).Volume())<1e-5
    for i,(x,y) in enumerate(ANCHORS):
        test('M4_'+str(i),cyl(x,y,-5,8,4).fuse(cyl(x,y,8,13,10)),B)
        test('driver_M4_'+str(i),cyl(x,y,8,140,9.5),B)
    # Lift the cover, place the dry panel in front of the uncompressed gasket, then the tapered retainer.
    for dz in [.5,3,9,12,29,51,69,80,110]:
        test('lid_path_'+str(dz),R.translate((0,0,dz)),together([B,P,K,L,W]))
    full=front_shape(98,58,14,YFACE-1,YFACE+2).cut(front_shape(88,48,9,-116,-109))
    test('window_drop',box(-18,GLASS_FRONT+.5,80,110,4,147),together([B,full]))
    for dz in [.5,1.,2.,4.,8.,12.,17.,21.,22.5,30.,40.,45.,55.,65.,70.,80.,90.]:
        k=key_at(K,dz)
        panel=P.translate((0,-min(.75,dz/30.),0))
        test('lock_slide_'+str(dz),k,together([B,panel]))
    test('handle_stop',K.translate((0,0,.69)),R)
    assert K.translate((0,0,1.0)).intersect(R).Volume()>1.
    assert max(stats.values())<1e-5
    return stats
def build():
    for p in [S,EDIT,TEST]:p.mkdir(exist_ok=True,parents=True)
    all_parts=parts()
    stats={'rev':'Field R6','units':'mm','print':{},'test_only':{}}
    a=cq.Assembly(name='ORNIS_TX2_FIELD_R6')
    for n,s in all_parts.items():
        assert s.isValid() and len(s.Solids())==1
        printable=int(n[:2])<4
        a.add(s,name=n,color=cq.Color(.97,.97,.965) if printable else
              (cq.Color(.38,.76,.87,.32) if n.startswith('04') else cq.Color(.1,.13,.14)))
        if printable:
            stats['print'][n]=save_mesh(s,n,S)
            stats['print'][n]['quantity']=1
            s.exportStep(str(EDIT/(n+'.step')))
    variants={}
    for kind,diam in PORTS.items():
        if kind==DEFAULT:continue
        # Subtract from the same solid to guarantee identical non-port geometry.
        b=all_parts['01_body'].cut(ycyl(GLAND_X,GLAND_Z,98,114,diam)).clean()
        assert b.isValid() and len(b.Solids())==1
        assert abs((all_parts['01_body'].Volume()-b.Volume())-pi*(diam**2-PORTS[DEFAULT]**2))<.0002
        folder=ROOT/'options'/kind
        folder.mkdir(exist_ok=True,parents=True)
        nf='01_body_'+kind
        variants[kind]=save_mesh(b,nf,folder)
        b.exportStep(str(folder/(nf+'.step')))
        vf=folder/(nf+'.3mf')
        package3mf(vf,tm.load_mesh(folder/(nf+'.stl')))
        validate_mesh(tm.load_scene(vf).to_geometry(),b.Volume())
    stats['alternativeBodies']=variants
    stats['defaultBody']=DEFAULT
    sample=box(35,-114,40,26,30,82)
    for n,part in [('A_tap_DC',gauge()),('B_track',all_parts['01_body'].intersect(sample)),('C_key',all_parts['03_window_lock'].intersect(sample))]:
        assert len(part.Solids())==1 and part.isValid()
        stats['test_only'][n]=save_mesh(part,'TEST_'+n,TEST)
    stats['common_volumes_mm3']=verify(all_parts)
    a.export(str(EDIT/'ORNIS_TX2_Field_R6.step'))
    stats['hardware_centres_mm']={'plate_Z':PLATE,'pcb_Z':PCB,'original_pcb_XY':PCB_HOLES,'lid_m3_XY':TOP_HOLES,
        'M4_XY':ANCHORS,'gland_XZ':[GLAND_X,GLAND_Z],'port_diameters':PORTS,'aerials_XYZ':[[-96,A_Y,A_Z],[B_X,105,B_Z]]}
    stats['scope']='Nominal geometry only. Tap after printing. No physical, fatigue, leak, cable flexibility, thermal or radio tests.'
    (EDIT/'checks.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(len(stats['common_volumes_mm3']),'checks passed')
if __name__=='__main__':build()
