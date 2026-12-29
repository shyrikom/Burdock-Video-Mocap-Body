"""Foot vertices belonging to this rig, evaluated on the skin or on rigidly attached parts."""
def discover(profile):
 import maya.cmds as c
 limbs={key:limb for key,limb in profile['limbs'].items() if key.startswith('leg.') and limb.get('contact')}
 if set(limbs)!={'leg.l','leg.r'}:return []
 joints={key:set(c.ls([limb['joints'][-1]]+(c.listRelatives(limb['joints'][-1],ad=True,type='joint',fullPath=True) or []),long=True)) for key,limb in limbs.items()}
 shapes=weighted_regions(joints)
 covered={key for _,ids in shapes for key in ids}
 if covered!=set(limbs):
  shapes=FootRegions(shapes,set(limbs)-covered)
  shapes.extend(rigid_regions({k:v for k,v in joints.items() if k not in covered}))
  if {key for _,ids in shapes for key in ids}!=set(limbs):return []
 return shapes


class FootRegions(list):
 """Additional calibration exists only for selected rigid attachments."""
 def __init__(self,weighted,keys):
  super().__init__(weighted)
  self.rigid_keys=keys
  self.planes={}


def remember_floor(profile,shapes,floor):
 """Measure the neutral up direction only for a broad, flat rigid sole."""
 import maya.cmds as c
 import maya.api.OpenMaya as om
 unit=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
 for key in getattr(shapes,'rigid_keys',()):
  points=[]
  for name,ids in shapes:
   if key not in ids:continue
   sel=om.MSelectionList();sel.add(name)
   pts=om.MFnMesh(sel.getDagPath(0)).getPoints(om.MSpace.kWorld)
   points.extend(pts[i] for i in ids[key])
  if not points:continue
  # Require ground samples distributed along most of the sole. A single
  # sphere, narrow tip or a shoe in a deliberately raised rest pose fails.
  xs=[p.x for p in points];zs=[p.z for p in points]
  spread=max(max(xs)-min(xs),max(zs)-min(zs))
  if spread<1.e-6:continue
  low=[p for p in points if p.y-floor/unit<.01*spread]
  if len(low)<2:continue
  x=[p.x for p in low];z=[p.z for p in low]
  if max(max(x)-min(x),max(z)-min(z))<.4*spread:continue
  point=profile['limbs'][key]['point']
  matrix=om.MMatrix(c.xform(point,q=True,ws=True,m=True))
  if abs(matrix.det3x3())<1.e-9:continue
  up=(om.MVector(0,1,0)*matrix.inverse()).normal()
  shapes.planes[key]=(up,matrix[13]-floor)


def level_hold(shapes,key,goal,floor,margin):
 """Preserve heading. Correct small tilt errors on a sustained flat hold."""
 import maya.api.OpenMaya as om
 plane=getattr(shapes,'planes',{}).get(key)
 if not plane:return False
 local,height=plane
 current=om.MMatrix(goal)
 up=(local*current).normal()
 vertical=om.MVector(0,1,0)
 if up*vertical<.98 or up*vertical>1.-1.e-9:return False
 level=current*up.rotateTo(vertical).asMatrix()
 goal[:12]=list(level)[:12]
 goal[13]=floor+height+margin
 return True


def rigid_regions(joints):
 """Rigid boots and toes under foot joints have no skinCluster to query.

 Only accept visible polygon geometry beneath the selected foot chain.
 Reject instancing, live deformers, independently driven accessories and
 helpers with drawing overrides. Keep the qualified DAG path throughout.
 """
 import maya.cmds as c
 import maya.api.OpenMaya as om
 shapes=[]
 visited=set()
 for key,anchors in sorted(joints.items()):
  for joint in sorted(anchors):
   for shape in sorted(c.listRelatives(joint,ad=True,fullPath=True,type='mesh') or []):
    if shape in visited:continue
    visited.add(shape)
    if not c.ls(shape,visible=True) or c.getAttr(shape+'.intermediateObject'):continue
    sel=om.MSelectionList();sel.add(shape);path=sel.getDagPath(0)
    if path.isInstanced():continue
    parent=shape.rsplit('|',1)[0]
    while parent and parent not in anchors:
     if (c.nodeType(parent)!='transform' or not c.getAttr(parent+'.inheritsTransform')
         or c.getAttr(parent+'.template') or any(c.listConnections(parent+'.'+attr,s=True,d=False)
             for attr in ('translate','rotate','scale','offsetParentMatrix'))):
      break
     if c.getAttr(parent+'.overrideEnabled') and c.getAttr(parent+'.overrideDisplayType')==1:break
     parent=parent.rsplit('|',1)[0]
    if parent not in anchors:continue
    if c.getAttr(shape+'.template') or (c.getAttr(shape+'.overrideEnabled') and c.getAttr(shape+'.overrideDisplayType')==1):continue
    history=c.listHistory(shape,pruneDagObjects=True) or []
    if any('geometryFilter' in (c.nodeType(node,inherited=True) or []) for node in history):continue
    try:count=om.MFnMesh(path).numVertices
    except (RuntimeError,ValueError):continue  # Empty placeholder shape.
    if count:shapes.append((shape,{key:list(range(count))}))
 return shapes


def weighted_regions(joints):
 """Match weighted skin regions to joint sets, including export skeletons."""
 import maya.cmds as c
 import maya.api.OpenMaya as om
 import maya.api.OpenMayaAnim as oma
 shapes=[]
 for node in c.ls(type='skinCluster') or []:
  sel=om.MSelectionList();sel.add(node);skin=oma.MFnSkinCluster(sel.getDependNode(0));influences=[p.fullPathName() for p in skin.influenceObjects()]
  # Some production rigs constrain a separate export skeleton, which owns the
  # skin. Follow that explicit connection rather than guessing joint names.
  drivers={}
  for n in influences:
   targets=set()
   for constraint in set(c.listConnections(n,s=True,d=False,type='parentConstraint') or []):
    targets.update(c.ls(c.parentConstraint(constraint,q=True,targetList=True) or [],long=True) or [])
   drivers[n]=targets
  columns={key:[i for i,n in enumerate(influences) if n in names or drivers[n] and drivers[n].issubset(names)] for key,names in joints.items()}
  if not any(columns.values()):continue
  for obj in skin.getOutputGeometry():
   # A skinCluster may also expose an empty construction cage, an
   # intermediate shape or an unloaded output, even with kMesh set.
   try:
    path=om.MDagPath.getAPathTo(obj)
    if not path.node().hasFn(om.MFn.kMesh) or om.MFnDagNode(path).isIntermediateObject:continue
    mesh=om.MFnMesh(path)
    if not mesh.numVertices:continue
    component=om.MFnSingleIndexedComponent()
    component.create(om.MFn.kMeshVertComponent)
    component.addElements(range(mesh.numVertices))
    weights,count=skin.getWeights(path,component.object())
   except (RuntimeError,ValueError):
    continue
   if count!=len(influences) or len(weights)!=count*mesh.numVertices:continue
   ids={}
   for key,cols in columns.items():
    if not cols:continue
    indices=[v for v in range(mesh.numVertices) if sum(weights[v*count+i] for i in cols)>.65]
    if indices:ids[key]=indices
   if ids:shapes.append((path.fullPathName(),ids))
 return shapes

def heights(shapes):
 import maya.api.OpenMaya as om
 result={};unit=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
 for name,ids in shapes:
  sel=om.MSelectionList();sel.add(name);points=om.MFnMesh(sel.getDagPath(0)).getPoints(om.MSpace.kWorld)
  for key,indices in ids.items():result[key]=min(result.get(key,float('inf')),min(points[i].y for i in indices)*unit)
 return result

def neutral_floor(profile,shapes):
 """Read the rig's floor at its default pose, preserving placement and keys."""
 import maya.cmds as c
 from .neutral_pose import defaults
 values=defaults(profile);static={p:c.getAttr(p) for p in values if not c.listConnections(p,s=True,d=False)};frame=c.currentTime(q=True);layer=None
 try:
  layer=c.animLayer('MHA_Reference_SoleTemporary',override=True)
  for plug,value in values.items():c.animLayer(layer,e=True,attribute=plug);c.setKeyframe(plug,time=frame,value=value,animLayer=layer)
  c.currentTime(frame,update=True);floor=min(heights(shapes).values())
 finally:
  if layer and c.objExists(layer):c.delete(layer)
  for plug,value in static.items():
   if not c.listConnections(plug,s=True,d=False):c.setAttr(plug,value)
  c.currentTime(frame,update=True)
 return floor
