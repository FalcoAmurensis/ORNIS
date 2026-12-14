from pathlib import Path
import cadquery as cq,json
import case as c
from routes import rf_geometry
def part(i):
    return cq.Shape.importBrep(str(Path('tmp/P2771_DevKit_3D_CAD_STEP_model')/f'{i}.brep')).translate((-90,-90,10.5)).rotate((0,0,0),(0,0,1),-90)
heatsink=part(1134);cover=part(1112)
out={'note':'Inferred U.FL locations within RF recess, not provided as receptacles by P2771 STEP. Axial accessibility probe, not a tool recommendation or confirmation of access on actual unit.','approximate_terminals':[]}
for k in range(2):
    x,y,z=rf_geometry(k)[0][0]
    probe=c.cyl(x,y,z+1.5,80,3.)
    plug=c.cyl(x,y,34.34,37.25,2.9)
    data=dict(estimate=[x,y,z])
    for tag,obj in [('XY_probe_D3_to_heatsink',probe.intersect(heatsink)),('XY_probe_D3_to_spreader',probe.intersect(cover)),('plug_estimate_to_spreader',plug.intersect(cover))]:
        data[tag+'_mm3']=round(sum(abs(s.Volume()) for s in obj.Solids()),6)
    out['approximate_terminals'].append(data)
print(out)
(c.EDIT/'terminal_access.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
