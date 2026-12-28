"""Selected source frames -> sparse editable poses on one owned override layer."""
import json,math
from pathlib import Path
from .evaluation import explicit_keys

@explicit_keys()
def apply(folder,target_root,source_frame,frame=None,contacts=True,fingers=True,stepped=True,cancelled=None,progress=None,free_hands=True,grips=('auto','auto')):
 from .adapter import RigError
 import maya.cmds as c
 args=(folder,target_root,source_frame,frame,contacts,fingers,stepped,cancelled,progress,free_hands,grips)
 try:
  return _apply(*args)
 except RigError as error:
  prefix = 'Target did not evaluate the requested value: '
  if not str(error).startswith(prefix):
   raise
  # Maya can keep a stale rotation output after removing a temporary layer.
  # The failed transfer has already rolled back. Refresh the affected control
  # before retrying once; do not bypass verification or skip any channels.
  plug = str(error)[len(prefix):].split(' (',1)[0]
  if not c.objExists(plug):
   raise
  if progress:progress('Обновление слоёв Maya и повтор переноса позы')
  c.dgdirty(plug.rsplit('.',1)[0])
  c.currentTime(c.currentTime(q=True),update=True)
  return _apply(*args)


def _apply(folder,target_root,source_frame,frame,contacts,fingers,stepped,cancelled,progress,free_hands=True,grips=('auto','auto')):
 import maya.cmds as c
 from .adapter import operation_transaction
 from . import rig_bridge
 from .pose_evaluation import ensure
 ensure()
 frame=round(c.currentTime(q=True)) if frame is None else int(frame)
 profile=rig_bridge.inspect_target(target_root);existing=[]
 for layer in rig_bridge.layers(profile['uuid'],profile['root']):
  data=json.loads(c.getAttr(layer+'.mhaReferenceData'))
  if data.get('mode')=='poses':existing.append(layer)
 if len(existing)>1:raise ValueError('Найдено несколько слоёв поз. Оставьте один слой поз Reference.')
 destination=existing[0] if existing else None
 if destination and (c.getAttr(destination+'.lock') or c.getAttr(destination+'.mute')):raise ValueError('Включите и разблокируйте слой поз Reference перед добавлением позы.')
 with operation_transaction('Reference Selected Pose',ensure_undo=True,restore_layers=True):
  c.currentTime(frame,update=True)
  # The temporary override is above the pose layer, so the existing layer
  # can remain active throughout calibration and sampling.
  result=rig_bridge.transfer(folder,target_root,start=frame,contacts=contacts,fingers=fingers,set_range=False,cancelled=cancelled,progress=progress,source_frame=source_frame,pose_layer=destination,free_hands=free_hands,grips=grips)
  temporary=result['layer'];history=[]
  if destination:
   data=json.loads(c.getAttr(destination+'.mhaReferenceData'));history=data.get('poses',[])
   expected={v['source']:c.xform(v['source'],q=True,ws=True,m=True) for v in profile['entries'].values()}
   samples=[]
   for plug in c.animLayer(temporary,q=True,attribute=True) or []:
    curve=c.animLayer(temporary,q=True,findCurveForPlug=plug)
    if not curve:continue
    value=c.keyframe(curve,q=True,eval=True,time=(frame,frame))[0]
    samples.append((plug,value))
   # Restore the destination's graph before writing its keys.
   from .layer_edit import remove_override,include_channels
   helpers=rig_bridge.removable_helpers(temporary,result)
   remove_override(temporary)
   if helpers:c.delete(helpers)
   # Register any new plugs (e.g. fingers enabled on the second key) with
   # the pose layer before setting keys, just as in the initial transfer.
   added=[p for p,_ in samples if not c.animLayer(destination,q=True,findCurveForPlug=p)]
   if added:include_channels(destination,added)
   if result.get('ik_guides'):
    data['ik_guides']=sorted(set(data.get('ik_guides',[])).union(result['ik_guides']))
   for plug,value in samples:
    old=c.animLayer(destination,q=True,findCurveForPlug=plug)
    if old and plug.rsplit('.',1)[-1] in ('rotateX','rotateY','rotateZ'):
     times=c.keyframe(old,q=True,timeChange=True) or []
     neighbors=[t for t in times if t!=frame]
     if neighbors:
      nearest=min(neighbors,key=lambda t:abs(t-frame));prior=c.keyframe(old,q=True,eval=True,time=(nearest,nearest))[0]
      period=360. if c.currentUnit(q=True,angle=True)=='deg' else 2*math.pi
      value+=round((prior-value)/period)*period
    if c.setKeyframe(plug,animLayer=destination,time=frame,value=value,noResolve=True,inTangentType='linear',outTangentType='step' if stepped else 'linear')!=1:
     raise ValueError('Не удалось записать ключ позы. Канал '+plug)
  else:
   destination=c.rename(temporary,'BVM_Poses#');data=json.loads(c.getAttr(destination+'.mhaReferenceData'))
   for curve in c.animLayer(destination,q=True,animCurves=True) or []:
    c.keyTangent(curve,e=True,time=(frame,frame),inTangentType='linear',outTangentType='step' if stepped else 'linear')
  history=[p for p in history if p['maya_frame']!=frame]
  history.append(dict(source=str(Path(folder).resolve()),source_frame=int(source_frame),maya_frame=frame,stepped=stepped,soles=result.get('soles',{})))
  history.sort(key=lambda p:p['maya_frame']);lo=history[0]['maya_frame'];hi=history[-1]['maya_frame']
  weight=destination+'.weight';boundaries={lo-1:0,lo:1,hi:1,hi+1:0}
  for t,value in boundaries.items():c.setKeyframe(weight,time=t,value=value,inTangentType='linear',outTangentType='step')
  for t in c.keyframe(weight,q=True,timeChange=True) or []:
   if t not in boundaries:c.cutKey(weight,time=(t,t),clear=True)
  data.update(mode='poses',poses=history,start=lo,end=hi,version=result['version'])
  c.setAttr(destination+'.mhaReferenceData',json.dumps(data),type='string');c.currentTime(frame,update=True)
  if existing:
   error=max(abs(a-b) for node,values in expected.items() for a,b in zip(values,c.xform(node,q=True,ws=True,m=True)))
   if error>1e-3:raise ValueError('Слой поз не смог точно сохранить рассчитанную позу. Изменение отменено; проверьте активные слои персонажа.')
  return dict(result,layer=destination,mode='poses',poses=history,start=frame,end=frame)
