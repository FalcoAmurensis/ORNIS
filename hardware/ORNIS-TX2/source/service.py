"""Accessory and field-service clearance checks for nominal R5 STEP, run after case.py.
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
g=c.ycyl(107,33,109,129,46).fuse(c.ycyl(107,33,91,109.5,25),c.ycyl(107,33,97,105,42))
wall=c.together([b,k,r])
stats={}
def clear(key,part,other):
    overlap=sum(abs(s.Volume()) for s in part.intersect(other).Solids())
    assert overlap<1e-5,(key,overlap)
    stats[key]=round(overlap,6)
# Example ISO 7380-2 M4 head. First drop a 35 mm long bolt into the hole,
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
# Verify ideal tool envelopes for the fasteners with the lid and antennas fitted.
for i,(x,y) in enumerate(c.TOP_HOLES):
    clear(f'roof_tool_to_gland_{i}',c.cyl(x,y,92,235,8),g)
    clear(f'cap_hole_outside_seal_{i}',c.cyl(x,y,68.5,93.65,6.9),c.lid_groove())
    assert y in (-107.5,116.5) and x in (-83.,127.)
# All four feet clear the sides of the original plate, also when lifting the cover.
# A simple bounding sweep protects the area above the rear fittings during service.
sweep=c.slab(22,-3,70.5,270,282,262,23)
clear('dc_fitting_below_lid',sweep,g)
for i,x in enumerate(c.RF_X):
    # Entire rod >= 15 mm beyond the RF seat, 12 mm diameter, lateral pivot in the XZ plane.
    clear(f'rod_outward_pivot_{i}',c.box(x,140.,94.,240,12,132),sweep)
    clear(f'boot_below_lid_{i}',c.ycyl(x,35,125,151,18),sweep)
    # Max diameter 14 covers hex, ferrule and a short rear termination (fitted from inside).
    clear(f'internal_crimp_{i}',c.ycyl(x,35,108,122.5,14),b)
    # The supplied bulkhead washer and nut are retained.
    clear(f'external_nut_{i}',c.ycyl(x,35,125,128.5,10.2),wall)
    clear(f'external_socket_{i}',c.ycyl(x,35,125,190,20),wall)
# Entry of the assumed small DC plug through the open housing. Locknut bore needs physical check.
clear('open_DC_bore',c.ycyl(c.GLAND_X,c.GLAND_Z,70,165,11.8),b)
# Uncompressed top seal must fit in the housing. No tack layer assumed.
raw=c.lidseal().fuse(c.lidseal().translate((0,0,.75))).clean()
clear('raw_top_ring',raw,b)
assert abs(raw.Volume()-c.lidseal().Volume()*3/c.GAP)<1e-4
# Pressure sensitivity only. Contact area times stress, not a torque or a stiffness prediction.
areas=dict(roof=c.lidseal().Volume()/c.GAP,window=c.winseal().Volume()/c.GAP)
loads={key:{str(kpa):round(ar*kpa/1e3,1) for kpa in [10,20,40]} for key,ar in areas.items()}
out={'scope':'Millimetres. Nominal STEP only. M4 access with lid fitted from the side using example L key. Rod and plug dimensions illustrative. Nut bore and installed cable strain relief need physical verification.',
     'example_m4':dict(head_diameter=9.4,head_height=2.2,drive_AF=2.5,shank_length_up_to=35,
                       example_tool='25 mm short leg, one end of a 2.5 mm AF L key. Horizontal leg extends outwards.'),
     'clearance_intersections_mm3':stats,
     'seal_force_illustration_N_at_kPa':loads,'force_note':'Uniform compression estimate only. Check actual material and tolerances. Not a force rating or recommended torque.'}
(c.EDIT/'service.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(len(stats),'service checks passed',loads)

