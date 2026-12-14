import ezdxf, math
from ezdxf import units, bbox
from pathlib import Path
from xml.etree import ElementTree as ET
import case as c
dst=c.ROOT/'cut'
dst.mkdir(exist_ok=True,parents=True)
# closed loops only, no dimensions on cutter layer
jobs={
    '04_window_PC_4mm':[(110,66,0)],
    '05_06_two_seals_3mm':[(250,215,17),(240,205,12),(98,58,14),(88,48,9)]}
for name,loops in jobs.items():
    doc=ezdxf.new('R2000');doc.units=units.MM
    doc.layers.add('CUT',color=7)
    m=doc.modelspace()
    W,H,_=loops[0]
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}">\n'
    for w,h,r in loops:
        dx=(W-w)/2;dy=(H-h)/2
        b=math.tan(math.pi/8)
        pts=([(r,0,0),(w-r,0,b),(w,r,0),(w,h-r,b),(w-r,h,0),(r,h,b),(0,h-r,0),(0,r,b)]
             if r else [(0,0,0),(w,0,0),(w,h,0),(0,h,0)])
        m.add_lwpolyline([(x+dx,y+dy,t) for x,y,t in pts],format='xyb',close=True,dxfattribs={'layer':'CUT'})
        svg+=f'<rect x="{dx}" y="{dy}" width="{w}" height="{h}" rx="{r}" stroke="black" stroke-width="0.1" fill="none"/>\n'
    (dst/(name+'.svg')).write_text(svg+'</svg>',encoding='utf-8')
    doc.saveas(dst/(name+'.dxf'))
    d=ezdxf.readfile(dst/(name+'.dxf'))
    assert d.units==4 and d.audit().has_errors==False
    assert len(d.modelspace())==len(loops) and len(ET.parse(dst/(name+'.svg')).getroot())==len(loops)
    def area(w,h,r):return w*h-(4-math.pi)*r*r
    for entity,(w,h,r) in zip(d.modelspace(),loops):
        b=bbox.extents([entity]); assert entity.closed and abs(b.size.x-w)<1e-6 and abs(b.size.y-h)<1e-6
    ar=sum((-1)**j*area(*q) for j,q in enumerate(loops))
    part=c.pane() if name.startswith('04') else c.together([c.lidseal(),c.winseal()])
    if name.startswith('05'):
        assert abs(c.lidseal().Volume()/c.GAP-(area(*loops[0])-area(*loops[1])))<.001
        assert abs(c.winseal().Volume()/c.GAP-(area(*loops[2])-area(*loops[3])))<.001
    assert abs(part.Volume()/ (4 if name.startswith('04') else c.GAP)-ar)<.001
    print(name,loops,'area',round(ar,2))
# Separate installation template for a flat horizontal support surface. Centers at X=8 and X=288.
doc=ezdxf.new('R2000');doc.units=units.MM
doc.layers.add('DRILL',color=3)
for x,y in c.ANCHORS: doc.modelspace().add_circle((x+126,y+130),2.25,dxfattribs={'layer':'DRILL'})
doc.saveas(dst/'mount_plate_M4_clearance_4x4.5.dxf')
q=ezdxf.readfile(dst/'mount_plate_M4_clearance_4x4.5.dxf')
assert len(q.modelspace())==4 and not q.audit().has_errors


# Machining profile for the RF panel holes, local coordinates (x,z) as viewed from the rear.
# No dimensions or center marks on the manufacturing layer. Lower flat at z=0.
doc=ezdxf.new('R2000');doc.units=units.MM
doc.layers.add('FINISH',color=7)
r,flat=3.25,2.75
k=math.sqrt(r*r-flat*flat)
alpha=math.asin(flat/r)
b=math.tan(alpha/4)
profile=[(r+k,0,b),(2*r,flat,math.tan(math.pi/8)),(r,flat+r,math.tan(math.pi/8)),(0,flat,b),(r-k,0,0)]
doc.modelspace().add_lwpolyline(profile,format='xyb',close=True,dxfattribs={'layer':'FINISH'})
rfpath=c.EDIT/'RF_Dhole_finish_2_places.dxf'
doc.saveas(rfpath)
q=ezdxf.readfile(rfpath)
ext=bbox.extents(q.modelspace())
assert q.units==4 and len(q.modelspace())==1 and not q.audit().has_errors and q.modelspace()[0].closed
assert abs(ext.size.x-6.5)<.0001 and abs(ext.size.y-6.0)<.0001
arcarea=math.pi*r*r-(math.acos(flat/r)*r*r-flat*k)
assert abs(arcarea-c.d_bore(0,0,0,1).Volume())<1e-6
from ezdxf.math import Vec2
segs=list(q.modelspace()[0].virtual_entities())
assert len(segs)==5 and segs[-1].dxftype()=='LINE'
for seg in segs[:4]:
    assert seg.dxftype()=='ARC' and abs(seg.dxf.radius-r)<1e-8
    assert (Vec2(seg.dxf.center)-Vec2(r,flat)).magnitude<1e-7
print('RF finishing profile verified',arcarea)

