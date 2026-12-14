"""Optional straight antennas on the existing ports. Envelope only, not a part drawing.
Run in the same directory as survey.py after case.py and survey.py.
Assume original 2 jacks and a flexible, round, 5 mm DC tail after a Ø11.8 × 24 mm boot.
"""
from pathlib import Path
import json, math
import numpy as np
import case as c, harness as h, routes as rw
from swivel import read, Y, Z
cq=c.cq
P=92.0875
MAXX=137.
X0=87.9
D=11.
def path(n=160,angle=33):
    # A 21.5 mm turn tilted down from the horizontal, then recover the pitch and rise to Z33.
    r=21.5
    co,si=math.cos,math.sin
    th=math.radians(angle)
    x0,y0,z0=109.15,-77.1625,31.1704
    x=x0+r
    q=[[x0+r*si(a),y0+r*(1-co(a))*co(th),z0-r*(1-co(a))*si(th)] for a in np.linspace(0,math.pi/2,n+1)]
    _,y,z=q[-1]
    q+=[[x,y+r*(si(th)-si(b)),z+r*(co(th)-co(b))] for b in np.linspace(th,0,n+1)[1:]]
    _,y,z=q[-1]
    q+=[[x,y+(30-y)*u,z+(33-z)*(3-2*u)*u*u] for u in np.linspace(0,1,n*2+1)[1:]]
    tail=rw.paths(n)[0][3*n:]
    assert np.linalg.norm(q[-1]-tail[0])<1.e-6
    return np.vstack([q,tail[1:]])
def rf_dc(dc,x):
    return [float(h.cylinder(dc,[X0,y,Z],[x,y,Z],D/2)-2.58) for y in Y]
def run():
    for k,y in zip([1154,1155],Y):
        a,b=h.boxes[k]
        assert np.allclose([b[0],(a[1]+b[1])/2,(a[2]+b[2])/2],[P,y,Z],atol=.001)
    default=h.dense(rw.paths(160)[0])
    q=path()
    dc=h.dense(q)
    out={'description':'Illustrative pair of straight envelopes for existing ports, mm. Not a particular antenna or an RF approval.',
         'assumptions':'P2771 C02 reference. Coupling fit and the two mating surfaces not tested. No boot beyond the first 24 mm. No play included except where stated. Sampled cable spacing subtracts 0.08 mm. Verify real parts and permissible bending.',
         'connector_tip_x':P,'envelope_x_range':[X0,MAXX],'diameter':D,'unoccupied_wall_gap_from_port':140.-P,
         'maximum_tested_projection':MAXX-P,'remaining_wall_gap_with_0.65_shift':140.-.65-MAXX,
         'default_path_max_projections_for_dc_gap_mm':{},'pair_gap':Y[1]-Y[0]-D}
    assert max(rf_dc(default,MAXX))<0 # DC overlaps both rods with the standard routing.
    for r in [0,1,2]:
        lo,hi=P,MAXX
        for j in range(24):
            x=(hi+lo)/2
            if min(rf_dc(default,x))>=r:lo=x
            else:hi=x
        out['default_path_max_projections_for_dc_gap_mm'][str(r)]=math.floor((lo-P)*100)/100.
    def bb(o):
        a=o.BoundingBox()
        return np.asarray([[a.xmin,a.ymin,a.zmin],[a.xmax,a.ymax,a.zmax]])
    def rd(x):return round(float(x),4)
    def rec(name,x):
        assert x>0,(name,x)
        out[name]=rd(x)
    rec('default_gap_at_29mm',min(rf_dc(default,P+29.)))
    out['default_at_44.9125mm']='collision with DC tail, both rods'
    out['low_path_parameters']={'turn_down_from_horizontal_deg':33,'bend_radius':21.5,
        'dc_boot_diameter_length':[11.8,24.],'flexible_diameter':5.,
        'centreline_length':rd(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),
        'xyz_samples':np.round(q[[0,80,160,320,480,640,800,960,-1]],4).tolist()}
    assert 21.49<h.radius(q)<21.51
    rec('low_to_housing',h.housing(dc)-2.58)
    rec('low_to_keepers',min(h.aabb(dc,bb(o)) for o in c.keepers())-2.58)
    rec('low_to_antenna_markers',min(h.aabb(dc,bb(o)) for o in c.markers())-2.58)
    rec('low_to_board',min(h.aabb(dc,b) for b in h.boxes.values())-2.58)
    rec('low_to_straight_pair',min(rf_dc(dc,MAXX)))
    boot=cq.Solid.makeCylinder(5.9,24.,(85.15,-77.1625,31.1704),(1,0,0))
    body,roof,lock=[read(c.EDIT/(n+'.step')) for n in ['01_body','02_lid','03_window_lock']]
    for k,y in enumerate(Y):
        tag='straight_'+str(k+1)+'_'
        rod=cq.Solid.makeCylinder(D/2,MAXX-X0,(X0,y,Z),(1,0,0))
        assert rod.isValid()
        rec(tag+'boot',rod.distance(boot))
        # Screen other fixed inventory conservatively with AABBs except the two mating jacks.
        a=bb(rod)
        rec(tag+'board',min(np.linalg.norm(np.maximum(0,np.maximum(a[0]-b[1],b[0]-a[1]))) for i,b in h.boxes.items() if i not in (1154,1155)))
        # Clear full vertical insert and lid approach including +/−0.65 mm xy and 0.75 mm upwards.
        drop=c.box((MAXX+X0)/2,y,108,MAXX-X0+1.30,D+1.30,162)
        upper=c.box((MAXX+X0)/2,y,11,MAXX-X0+1.30,D+1.30,63)
        rec(tag+'body_drop',drop.distance(body))
        rec(tag+'roof_approach',upper.distance(roof))
        rec(tag+'lock',drop.distance(lock))
        for kind in c.PORTS:rec(tag+'gland_'+kind,drop.distance(c.dc_fitting(kind)))
    (c.EDIT/'optional_straight.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print('straight envelopes',out['default_path_max_projections_for_dc_gap_mm'],'low',out['low_to_straight_pair'],'boot',out['straight_1_boot'],'board',out['straight_1_board'])
if __name__=='__main__':run()
