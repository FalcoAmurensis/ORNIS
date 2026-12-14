"""Accessory and field-service clearance checks for nominal R6 STEP, run after case.py.
Envelopes are illustrative and do not replace the hardware suppliers' installation procedures.
"""
import math, json
import case as c
from pathlib import Path
cq=c.cq
def imported(name):
    return cq.importers.importStep(str(c.EDIT/(name+'.step'))).val()
b=imported('01_body')
r=imported('02_lid')
k=imported('03_window_lock')
g=c.dc_fitting()
wall=c.together([b,k,r])
stats={}
def clear(key,part,other):
    overlap=sum(abs(s.Volume()) for s in part.intersect(other).Solids())
    assert overlap<1e-5,(key,overlap)
    stats[key]=round(overlap,6)
# ISO 7380-1 M4 head and ISO 7089 washer. First drop a 35 mm long bolt into the hole,
# then use a short 2.5 mm AF L-key from the outside. Check a volume larger
# than the swept arm and shaft; short leg up to 25 mm high, long arm +/-40 degrees.
for i,(x,y) in enumerate(c.ANCHORS):
    side=1 if x>0 else -1
    clear(f'mount_head_lift_{i}',c.cyl(x,y,8,47,9.4),wall)
    clear(f'hex_short_leg_{i}',c.cyl(x,y,10,37,4),wall)
    clear(f'hex_long_arm_{i}',c.box(x+48*side,y,33,102,132,8),wall)
    assert abs(x-22)==140
    # The overhanging skirt blocks access from vertically above with the lid in place.
    assert r.intersect(c.cyl(x,y,11,120,3)).Volume()>0.
# Verify ideal tool envelopes for the fasteners with the lid and internal antennas fitted.
for i,(x,y) in enumerate(c.TOP_HOLES):
    clear(f'roof_tool_to_gland_{i}',c.cyl(x,y,92,235,8),g)
    clear(f'cap_hole_outside_seal_{i}',c.cyl(x,y,68.5,94.15,7),c.lid_groove())
    assert y in (-107.5,116.5) and x in (-83.,127.)
# All four feet clear the sides of the original plate, also when lifting the cover.
# A simple bounding sweep protects the area above the rear fittings during service.
sweep=c.slab(22,-3,70.5,270,282,262,23)
clear('dc_fitting_below_lid',sweep,g)
for which,d in c.PORTS.items():
    body=b if which==c.DEFAULT else cq.importers.importStep(str(c.ROOT/'options'/which/('01_body_'+which+'.step'))).val()
    assert body.isValid() and len(body.Solids())==1
    fit=c.dc_fitting(which)
    clear(which+'_body_to_gland',body,fit)
    clear(which+'_lid_path',sweep,fit)
    clear(which+'_bore',c.ycyl(107,33,94,130,d-.01),body)
    # No raised feature or recess in the bearing annulus, on either side.
    annulus=c.ycyl(107,33,105,109,{'M12':20,'M16':25,'K25':46}[which]).cut(c.ycyl(107,33,99,111,d+.01))
    assert abs(annulus.cut(body).Volume())<.0001
    for i,part in enumerate(c.aerials()):
        clear(which+'_RF_'+str(i),part,body)
        clear(which+'_feed_to_gland'+str(i),part,fit)
for i,(x,y) in enumerate(c.ANCHORS):
    washer=c.cyl(x,y,8,8.8,9.).cut(c.cyl(x,y,7.9,9.,4.3))
    clear('actual_washer_'+str(i),washer,b)
    clear('M4_head_'+str(i),c.cyl(x,y,8.8,11,7.6),wall)
for i,(x,y) in enumerate(c.TOP_HOLES):
    washer=c.cyl(x,y,92,92.5,7.).cut(c.cyl(x,y,91,93,3.2))
    clear('lid_washer_'+str(i),washer,wall)
    assert abs(c.cyl(x,y,91.9,92,7.).cut(c.cyl(x,y,91,93,3.65)).cut(r).Volume())<1e-5
# Uncompressed top seal must fit in the housing. No tack layer assumed.
raw=c.lidseal().fuse(c.lidseal().translate((0,0,.75))).clean()
clear('raw_top_ring',raw,b)
assert abs(raw.Volume()-c.lidseal().Volume()*3/c.GAP)<1e-4
# Pressure sensitivity only. Contact area times stress, not a torque or a stiffness prediction.
areas=dict(roof=c.lidseal().Volume()/c.GAP,window=c.winseal().Volume()/c.GAP)
loads={key:{str(kpa):round(ar*kpa/1e3,1) for kpa in [10,20,40]} for key,ar in areas.items()}
out={'scope':'Millimetres. Nominal STEP only. M4 access with lid fitted from the side using example L key. Fitting and plug envelopes illustrative. Check locknut, connector and installed lead.',
     'example_m4':dict(head_diameter=7.6,washer_OD_ID_T=[9,4.3,.8],head_height=2.2,drive_AF=2.5,shank_length_up_to=35,
                       example_tool='25 mm short leg, one end of a 2.5 mm AF L key. Horizontal leg extends outwards.'),
     'lid_M3':dict(washer_OD_ID_T=[7,3.2,.5],head_diameter=5.7,drive_AF=2,head_height=1.65,thread_engagement=7.5),
     'clearance_intersections_mm3':stats,
     'seal_force_illustration_N_at_kPa':loads,'force_note':'Uniform compression estimate only. Check actual material and tolerances. Not a force rating or recommended torque.'}
(c.EDIT/'service.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(len(stats),'service checks passed',loads)
