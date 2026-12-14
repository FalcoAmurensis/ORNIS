import cadquery as cq,sys,json,hashlib
from pathlib import Path
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location
f = sys.argv[1] if len(sys.argv)>1 else 'vendor/P2771_DevKit_3D_CAD_STEP_model.stp'
assert hashlib.sha256(Path(f).read_bytes()).hexdigest()=='cd3cd864267b78b7b4a4ade1810ed7408be923214440be779cce8c4d66b2331c', 'The reference index map is for P2771 C02 only.'
doc=TDocStd_Document(TCollection_ExtendedString('Doc'))
st=XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
r=STEPCAFControl_Reader()
r.SetColorMode(False)
r.SetNameMode(True)
print(r.ReadFile(f),flush=True)
print(r.Transfer(doc),flush=True)
roots=TDF_LabelSequence()
st.GetFreeShapes(roots)
def name(l):
 n=TDataStd_Name()
 return n.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(),n) else 'unnamed'
groups=[]
target=Path('tmp/P2771_DevKit_3D_CAD_STEP_model')
target.mkdir(exist_ok=True,parents=True)
def visit(label,loc,path):
 if st.IsReference_s(label):
  l=TDF_Label()
  st.GetReferredShape_s(label,l)
  loc=loc.Multiplied(st.GetLocation_s(label))
  label=l
 nm=name(label)
 if st.IsAssembly_s(label):
  m=TDF_LabelSequence()
  st.GetComponents_s(label,m)
  for i in range(1,m.Length()+1): visit(m.Value(i),loc,path+[nm])
 else:
  shape=cq.Shape.cast(st.GetShape_s(label).Moved(loc))
  if shape.wrapped.IsNull():return
  b=shape.BoundingBox()
  box=[round(x,4) for x in (b.xmin,b.ymin,b.zmin,b.xmax,b.ymax,b.zmax)]
  idx=len(groups)
  groups.append([idx,nm,box,path])
  if max(b.xlen,b.ylen,b.zlen)>5 or b.zmax>26 or min(b.xmin,b.ymin)<4 or max(b.xmax,b.ymax)>176:
   shape.exportBrep(str(target/f'{idx}.brep'))
   print(idx,nm,*box)
for i in range(1,roots.Length()+1):visit(roots.Value(i),TopLoc_Location(),[])
(target/'parts.json').write_text(json.dumps(groups,indent=1))
print('total',len(groups))
