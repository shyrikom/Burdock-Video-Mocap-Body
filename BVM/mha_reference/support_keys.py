"""Refine nonlinear FK interpolation at quarter frames on the owned layer."""
import math

def source_spans(events, states, start, source_fps, scene_fps):
 spans=[]
 for event in events:
  side=int(event['limb']=='leg.r')
  def index(frame):return min(len(states)-1,max(0,round((frame-start)*source_fps/scene_fps)))
  lo,hi=index(event['start']),index(event['end'])
  while lo>0 and states[lo-1][side]>0:lo-=1
  while hi+1<len(states) and states[hi+1][side]>0:hi+=1
  # Rounding the source index can put the first exact source sample a
  # fraction of a frame *after* the already planted Maya key (or the last
  # one before release). Cover both endpoints. refine() still checks the
  # source state at every subframe, including any genuine flight between.
  spans.append((min(event['start'],start+lo*scene_fps/source_fps),
                max(event['end'],start+hi*scene_fps/source_fps)))
 return spans


def refine(layer,target,pelvis,events,states,start,end,shapes,floor,unit,cancelled=None,
           source_states=None,source_fps=None,scene_fps=None,roll_samples=()):
 import maya.cmds as c
 import maya.api.OpenMaya as om
 from .support_fk import SupportWriter
 writer=SupportWriter(layer)
 from .sole_surface import heights
 from .leg_pose import targets as leg_targets
 keys=['leg.l','leg.r'];limbs=[target['limbs'][k] for k in keys];anchors={};count=0;max_shift=0.
 use_source=source_states is not None and len(source_states)>0 and source_fps and scene_fps
 spans=source_spans(events,source_states,start,source_fps,scene_fps) if use_source else [(e['start'],e['end']) for e in events]
 def check():
  if cancelled and cancelled():raise ValueError('Перенос отменён.')
 for n,e in enumerate(events):
  c.currentTime(e['anchor_frame'],update=True);side=e['limb'][-1];node=target['entries'].get('ball.'+side,{}).get('source',target['limbs'][e['limb']]['point']);anchors[n]=c.xform(node,q=True,ws=True,t=True)
 for step in range(1,(end-start)*4):
  if step%4==0:continue
  check();frame=start+step/4.;c.currentTime(frame,update=True)
  source_index=min(len(source_states)-1,round((frame-start)*source_fps/scene_fps)) if use_source else None
  active={keys.index(e['limb']):(n,e) for n,e in enumerate(events) if spans[n][0]<=frame<=spans[n][1]
          and (not use_source or source_states[source_index][keys.index(e['limb'])]>0)}
  rolling={side for side in (0,1) if (source_index,side) in roll_samples}
  if not active and not rolling and min(heights(shapes).values())>=floor+.04*unit:continue
  touched=False
  for iteration in range(3):
   low=heights(shapes);goals=[c.xform(l['point'],q=True,ws=True,m=True) for l in limbs];need=False
   for side,key in enumerate(keys):
    if side in active:
     n,e=active[side]
     if use_source:
      state=source_states[source_index][side]
     else:state=states[min(len(states)-1,round(frame-start))][side]
     if state==2 and e.get('heel_local'):
      # A toe controller can rotate under the ankle even on a planted heel.
      ankle=c.xform(limbs[side]['joints'][2],q=True,ws=True,m=True)
      p=om.MPoint(*e['heel_local'])*om.MMatrix(ankle);point=[p.x,p.y,p.z];anchor=e['heel_anchor']
     else:
      node=target['entries'].get('ball.'+key[-1],{}).get('source',limbs[side]['point']);point=c.xform(node,q=True,ws=True,t=True);anchor=anchors[n]
     for axis in (0,2):
      delta=anchor[axis]-point[axis];goals[side][12+axis]+=delta;need=need or abs(delta)>.002*unit
     dy=floor+.08*unit-low[key]
    elif side in rolling:dy=floor+.08*unit-low[key]
    else:dy=max(0.,floor+.04*unit-low[key])
    goals[side][13]+=dy;need=need or abs(dy)>.01*unit
   if not need:break
   touched=True
   delta=0.;limit=float('inf')
   references=[[c.xform(n,q=True,ws=True,m=True) for n in limb['joints']+[limb['point']]] for limb in limbs]
   for side,limb in enumerate(limbs):
    h,k,a=[om.MVector(*c.xform(n,q=True,ws=True,t=True)) for n in limb['joints']];current=om.MMatrix(c.xform(limb['point'],q=True,ws=True,m=True));g=om.MPoint(a.x,a.y,a.z)*current.inverse()*om.MMatrix(goals[side]);reach=(k-h).length()+(a-k).length()-1e-5*unit;limit=min(limit,reach*.01)
    horizontal=(h.x-g.x)**2+(h.z-g.z)**2
    if horizontal>reach*reach:raise ValueError('Межкадровая опора недостижима по горизонтали.')
    delta=min(delta,math.sqrt(max(0.,reach*reach-horizontal))-(h.y-g.y))
   if abs(delta)>limit:raise ValueError('Межкадровая поправка таза превышает один процент длины ноги.')
   if abs(delta)>1e-5*unit:
    m=c.xform(pelvis,q=True,ws=True,m=True);m[13]+=delta;writer.translate(frame,pelvis,m,.0001*unit);max_shift=max(max_shift,abs(delta))
   for side,limb in enumerate(limbs):
    full_goal=leg_targets(limb,goals[side],references[side])
    writer.leg(frame,limb,full_goal,.001*unit)
  count+=int(touched)
 return dict(fk_direct=writer.accepted,fk_numeric=writer.fallback,refined_samples=count,step_frames=.25,max_pelvis_shift=max_shift)
