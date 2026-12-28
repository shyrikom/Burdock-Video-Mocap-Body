"""Remove free-leg rotation spikes while preserving every planted key."""
import json,subprocess,time,uuid,math
def stabilize(layer,target,events,start,end,cancelled=None):
 import maya.cmds as c
 import maya.api.OpenMaya as om
 from .paths import ROOT,GEM_PYTHON,RETARGET_CACHE
 if not events or end-start<4:return dict(controls=0)
 curves={};anchors={};factor=math.pi/180 if c.currentUnit(q=True,angle=True)=='deg' else 1.
 for event in events:
  limb=target['limbs'][event['limb']]
  for node in limb['controls']:
   row=curves.setdefault(node,dict(quaternions=[],fixed=[False]*(end-start+1),order=c.getAttr(node+'.rotateOrder')))
   for frame in range(event['start'],event['end']+1):row['fixed'][frame-start]=True
 def check():
  if cancelled and cancelled():raise ValueError('Перенос отменён.')
 for frame in range(start,end+1):
  check();c.currentTime(frame,update=True)
  for node,row in curves.items():
   v=c.getAttr(node+'.rotate')[0];q=om.MEulerRotation(*(v[i]*factor for i in range(3)),row['order']).asQuaternion();row['quaternions'].append([q.x,q.y,q.z,q.w])
  for event in events:
   if event['start']<=frame<=event['end']:
    point=target['limbs'][event['limb']]['point'];anchors[(frame,point)]=c.xform(point,q=True,ws=True,m=True)
 folder=RETARGET_CACHE/('transitions_'+uuid.uuid4().hex[:10]);folder.mkdir(parents=True);source=folder/'input.json';output=folder/'output.json';source.write_text(json.dumps(dict(curves=curves,fps=om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit()))),encoding='utf-8')
 with (folder/'solver.log').open('w',encoding='utf-8') as log:
  process=subprocess.Popen([str(GEM_PYTHON),str(ROOT/'mha_reference/fit_transition_rotations.py'),str(source),str(output)],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  try:
   while process.poll() is None:check();time.sleep(.05)
  except BaseException:
   if process.poll() is None:process.terminate();process.wait()
   raise
 if process.returncode:raise ValueError('Не удалось сгладить переходы опоры: '+(folder/'solver.log').read_text(encoding='utf-8',errors='replace')[-1200:])
 result=json.loads(output.read_text())
 for node,row in curves.items():
  previous=None
  for i,frame in enumerate(range(start,end+1)):
   check();angles=om.MQuaternion(*result['curves'][node][i]).asEulerRotation();angles.reorderIt(row['order'])
   if previous is not None:angles=angles.closestSolution(previous)
   previous=angles
   if row['fixed'][i]:continue
   for axis,value in zip('XYZ',(angles.x,angles.y,angles.z)):c.setKeyframe(node+'.rotate'+axis,time=frame,value=value/factor,animLayer=layer,inTangentType='linear',outTangentType='linear')
 error=0.
 for (frame,point),expected in anchors.items():
  check();c.currentTime(frame,update=True);actual=c.xform(point,q=True,ws=True,m=True);error=max(error,max(abs(a-b) for a,b in zip(actual,expected)))
 if error>1e-4:raise ValueError('Сглаживание изменило опорную стопу; перенос отменён.')
 return dict(controls=len(curves),max_rotation_change=max(result['max_change_degrees'].values(),default=0.),planted_matrix_error=error,diagnostics=str(folder))
