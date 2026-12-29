"""Retain captured flight clearance and constrain observed sole/toe contacts.

Contact detection is upstream and automatic. No clip names or frame labels are
used here. All goals and original poses are sampled before the layer is edited.
"""
import json, math, os, subprocess, time, uuid

class ContactError(ValueError):
    code = 'contacts'

    def __init__(self, frame=None, role='leg'):
        self.frame, self.role = frame, role
        super().__init__('Не удалось точно зафиксировать стопы. Можно перенести движение без фиксации или создать скелет с анимацией.')


def _heel_at_goal(local, row, goal):
 """Follow the heel in ankle space, even if the FK effector is a rotating toe."""
 import maya.api.OpenMaya as om
 ankle=om.MMatrix(row['reference'][2])
 return om.MPoint(*local)*ankle*om.MMatrix(row['point']).inverse()*om.MMatrix(goal)


def _flight_room(states,desired,clearance_scale,margin,fps,knee_intervals=()):
 # Only change the sole height on a confirmed flight bounded by foot
 # support. An unobserved foot, a walking step and a held pose stay fixed.
 room=[[0.,0.] for _ in states]
 i=0
 while i<len(states):
  if any(states[i]):
   i+=1
   continue
  first=i
  while i<len(states) and not any(states[i]):i+=1
  if first==0 or i==len(states) or not max(3,round(.1*fps))<=i-first<=1.2*fps:
   continue
  if any(a<=i and b>=first-1 for a,b in knee_intervals):
   continue
  for j in range(first,i):
   room[j]=[max(0.,v*clearance_scale-margin) for v in desired[j]]
 return room if any(any(row) for row in room) else None


def correct(layer,target,pairs,data,start,end,fps,scale,shapes,floor,cancelled=None,mapping=None,
            different_proportions=False,allow_flight=True,knee_intervals=(),camera_rotation=None,rest_pose=None):
 import maya.cmds as c
 import maya.api.OpenMaya as om
 from .support_fk import SupportWriter
 writer=SupportWriter(layer)
 from .sole_surface import heights
 from .leg_pose import targets as leg_targets
 from .paths import ROOT,GEM_PYTHON,RETARGET_CACHE,SCRATCH
 if not shapes or not data.get('states') or floor is None:return {}
 if not data.get('sole_clearance'):raise ValueError('Обновите подготовку результата: нужны высоты подошв.')
 keys=['leg.l','leg.r'];limbs=[target['limbs'][k] for k in keys]
 pelvis=next(p['target'] for p in pairs if p.get('role') in ('pelvis','pelvis.position') and p.get('translation'))
 folder=RETARGET_CACHE/('support_'+uuid.uuid4().hex[:10]);folder.mkdir(parents=True)
 def check():
  if cancelled and cancelled():raise ValueError('Перенос отменён.')
 def pos(m):return om.MVector(*list(m)[12:15])
 def sample(array,index):
  x=min(len(array)-1,index*data['fps']/fps);lo=int(x);hi=min(lo+1,len(array)-1);return [a*(1-x+lo)+b*(x-lo) for a,b in zip(array[lo],array[hi])]
 unit=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit());clearance_scale=scale*unit;margin=.08*unit
 from . import weight_transfer, support_stance
 guide=allow_flight and camera_rotation and not knee_intervals
 contact_states=weight_transfer.landing_states(data,fps) if guide else data['states']
 N=end-start+1;states=[contact_states[min(len(contact_states)-1,round(i*data['fps']/fps))] for i in range(N)]
 desired=[sample(data['sole_clearance'],i) for i in range(N)]
 source_feet=[];source_hips=[];source_lengths=[]
 if mapping is not None:
  transform=om.MMatrix(mapping)
  for prefix in ('Left','Right'):
   chains=[]
   for name in ('Leg','Shin','Foot'):
    j=data['names'].index(prefix+name);chains.append([list(om.MPoint(*row[j][12:15])*transform)[:3] for row in data['world']])
   source_hips.append(chains[0]);source_feet.append(chains[2])
   source_lengths.append((om.MVector(*chains[1][0])-om.MVector(*chains[0][0])).length()+(om.MVector(*chains[2][0])-om.MVector(*chains[1][0])).length())
 rows=[];goals=[];rootm=[];initial=[]
 for i,f in enumerate(range(start,end+1)):
  check();c.currentTime(f,update=True);rootm.append(c.xform(pelvis,q=True,ws=True,m=True));low=heights(shapes);initial.append([low[k]-floor for k in keys]);row=[];goal=[]
  for s,limb in enumerate(limbs):
   h,k,a=[om.MMatrix(c.xform(n,q=True,ws=True,m=True)) for n in limb['joints']];point=om.MMatrix(c.xform(limb['point'],q=True,ws=True,m=True));u=pos(k)-pos(h);v=pos(a)-pos(k)
   ball=target['entries'].get('ball.'+('l' if s==0 else 'r'),{}).get('source',limb['point']);bm=om.MMatrix(c.xform(ball,q=True,ws=True,m=True))
   row.append(dict(hip=list(pos(h)),ankle=list(pos(a)),point=list(point),ball=list(bm),ball_node=ball,lengths=[u.length(),v.length()],angle=math.acos(max(-1.,min(1.,u.normal()*v.normal()))),reference=[list(h),list(k),list(a),list(point)]))
   g=list(point)
   if source_feet:
    source_ankle=om.MVector(*sample(source_feet[s],i));source_hip=om.MVector(*sample(source_hips[s],i))
    captured=pos(h)+(source_ankle-source_hip)*((u.length()+v.length())/source_lengths[s])
    # Some rigs solve at the ball. Translating the effector by the ankle
    # displacement preserves the actual ankle-to-effector offset at this pose.
    ankle_move=list(captured-pos(a))
    for axis in (0,2):g[12+axis]+=ankle_move[axis]
   g[13]+=(margin if states[i][s]>0 else max(margin,desired[i][s]*clearance_scale))-initial[i][s];goal.append(g)
  rows.append(row);goals.append(goal)
 # A rolling forefoot keeps its pivot, not its ankle, stationary horizontally.
 # Flat support also keeps the measured foot orientation. Flight keeps the
 # original clearance; blending a ground hold into flight would erase takeoff.
 # Flight already contains the proportion-adjusted captured ankle path.
 # Fade only the extra contact displacement, never the earlier retarget
 # correction a second time. Otherwise a landing overshoots before snapping
 # back to its anchor and may become unreachable even with a valid source.
 unlocked_goals=[[list(g) for g in frame] for frame in goals]
 events=[]
 for s,key in enumerate(keys):
  lo=0
  while lo<N:
   if states[lo][s]<=0:lo+=1;continue
   hi=lo+1
   while hi<N and states[hi][s]>0:hi+=1
   core=[i for i in range(lo,hi) if states[i][s]==3];anchor=core[len(core)//2] if core else (lo+hi-1)//2
   base=rows[anchor][s];base_goal=list(goals[anchor][s])
   from .sole_surface import level_hold
   flat=(len(core)==hi-lo and (len(core)>=3 or N==1)
         and level_hold(shapes,key,base_goal,floor,margin))
   bp=om.MPoint(*base['ball'][12:15])*om.MMatrix(base['point']).inverse()*om.MMatrix(base_goal);pivot=[bp.x,bp.y,bp.z];corrections=[];heel_local=None;heel_anchor=None
   if any(states[i][s]==2 for i in range(lo,hi)):
    c.currentTime(anchor+start,update=True)
    # Measure heel geometry in the sampled pose. The goal has already
    # moved in world space and its point can be an animated toe joint.
    forward=pos(base['ball'])-om.MVector(*base['ankle']);forward.y=0.;points=[]
    for name,ids in shapes:
     if key not in ids:continue
     selection=om.MSelectionList();selection.add(name);vertices=om.MFnMesh(selection.getDagPath(0)).getPoints(om.MSpace.kWorld)
     unit=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
     points.extend(om.MPoint(v.x*unit,v.y*unit,v.z*unit) for v in (vertices[j] for j in ids[key]))
    if forward.length()<1.e-6:
     forward=sum((om.MVector(p.x,p.y,p.z) for p in points),om.MVector())/len(points)-om.MVector(*base['ankle'])
     forward.y=0.
    points.sort(key=lambda p:om.MVector(p.x,p.y,p.z)*forward)
    back=points[:max(1,len(points)//8)];heel=min(back,key=lambda p:p.y)
    local=heel*om.MMatrix(base['reference'][2]).inverse();heel_local=[local.x,local.y,local.z]
    mapped_heel=heel*om.MMatrix(base['point']).inverse()*om.MMatrix(base_goal)
    heel_anchor=[mapped_heel.x,mapped_heel.y,mapped_heel.z]
   for i in range(lo,hi):
    old=rows[i][s];g=goals[i][s]
    if states[i][s]==3:
     g[:12]=base_goal[:12]
     if flat:g[13]=base_goal[13]
     for axis in (0,2):g[12+axis]=base_goal[12+axis]
    elif states[i][s]==2:
     hp=_heel_at_goal(heel_local,old,g)
     for axis in (0,2):g[12+axis]+=heel_anchor[axis]-[hp.x,hp.y,hp.z][axis]
    else:
     bp=om.MPoint(*old['ball'][12:15])*om.MMatrix(old['point']).inverse()*om.MMatrix(g)
     for axis in (0,2):g[12+axis]+=pivot[axis]-[bp.x,bp.y,bp.z][axis]
    corrections.append([g[12+a]-unlocked_goals[i][s][12+a] for a in (0,2)])
   for edge,step,delta in [(lo-1,-1,corrections[0]),(hi,1,corrections[-1])]:
    for distance in range(2):
     i=edge+step*distance
     if not 0<=i<N or states[i][s]>0:break
     weight=(2-distance)/3.;weight=weight*weight*(3-2*weight)
     for j,axis in enumerate((0,2)):goals[i][s][12+axis]+=delta[j]*weight
   events.append(dict(limb=key,start=lo+start,end=hi-1+start,fade=0,enabled=True,pivot='ball',anchor_frame=anchor+start,heel_local=heel_local,heel_anchor=heel_anchor))
   lo=hi
 from .pose_consistency import recover_pivots,knee_weight
 from .leg_clearance import opening_stance,guide_hops
 separation=opening_stance(rows,goals,states,fps,shapes,unit,start,events) if camera_rotation else 0.
 rest_feet=[(rest_pose or {}).get(l['point'],{}).get('matrix') for l in limbs]
 pivots=recover_pivots(rows,goals,states,desired,fps,clearance_scale,margin,rest_feet) if guide else []
 if not events and not pivots:return {}
 from .support_balance import shift_support,pivot_swivels,heel_rolls
 # Only restore vertical contact during a roll. Both horizontal anchors,
 # the captured path between them and the source labels stay independent.
 rolls=heel_rolls(data) if guide else []
 roll_samples={(i,s) for s,a,b in rolls for i in range(a,b)}
 rolling=set()
 if roll_samples:
  for i in range(N):
   for s in range(2):
    if (round(i*data['fps']/fps),s) in roll_samples:
     goals[i][s][13]+=margin-max(margin,desired[i][s]*clearance_scale)
     desired[i][s]=0.
     rolling.add((i,s))
 shift_support(data,mapping,camera_rotation,fps,rows,rootm)
 jump={}
 if allow_flight and camera_rotation:
  from .jump_balance import adjust
  knees=[(a*fps/data['fps'],b*fps/data['fps']) for a,b in knee_intervals]
  jump=adjust(data,mapping,camera_rotation,fps,knees,rows,goals,rootm,states,desired,clearance_scale)
 hop=guide_hops(rows,goals,states,data,fps,mapping,camera_rotation) if guide else {}
 # Scaling the source sole height and the hip-to-ankle direction separately
 # can request a foot beyond the target leg's reach during an inverted swing.
 # Keep an airborne goal on the same ray, inside the target leg's reach.
 # A support goal or a foot close to its landing surface stays fixed.
 clearance_adjustments=[]
 for i,row in enumerate(rows):
  if any(state>0 for state in states[i]):continue
  for s,r in enumerate(row):
   length=sum(r['lengths'])
   if desired[i][s]*clearance_scale<.12*length:continue
   goal=goals[i][s]
   ankle=om.MPoint(*r['ankle'])*om.MMatrix(r['point']).inverse()*om.MMatrix(goal)
   delta=om.MVector(ankle.x,ankle.y,ankle.z)-om.MVector(*r['hip'])
   limit=length-.02*unit
   if delta.length()<=limit:continue
   adjustment=delta.normal()*limit-delta
   for axis,value in enumerate(adjustment):goal[12+axis]+=value
   desired[i][s]+=adjustment.y/clearance_scale
   clearance_adjustments.append(dict(frame=i+start,side=keys[s],cm=adjustment.length()/unit))
 before=max([math.hypot(rows[i][keys.index(e['limb'])]['ball'][12]-rows[e['anchor_frame']-start][keys.index(e['limb'])]['ball'][12],rows[i][keys.index(e['limb'])]['ball'][14]-rows[e['anchor_frame']-start][keys.index(e['limb'])]['ball'][14]) for e in events for i in range(e['start']-start,e['end']-start+1)]+[0.])
 shift=0.;final=[]
 SCRATCH.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,TEMP=str(SCRATCH),TMP=str(SCRATCH),TMPDIR=str(SCRATCH),
          PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',PYTHONNOUSERSITE='1',MKL_NUM_THREADS='1')
 for key in ('PYTHONHOME','PYTHONPATH','VIRTUAL_ENV','QT_PLUGIN_PATH','QML2_IMPORT_PATH'):
  env.pop(key,None)
 knees=[(a*fps/data['fps'],b*fps/data['fps']) for a,b in knee_intervals]
 available=_flight_room(states,desired,clearance_scale,margin,fps,knees) if allow_flight else None
 stationary=None
 for iteration in range(3):
  payload=dict(relative=[],weights=[[1.,1.]]*N,anchors=[[0,0]]*N,angles=[],lengths=[],trajectory=[m[12:15] for m in rootm],fps=fps,allow_first_shift=True,fixed_foot_targets=True,sole_mode=True)
  payload.update(planted=[[v>0 for v in pair] for pair in states],
                 available=available,different_proportions=different_proportions)
  for i,row in enumerate(rows):
   rel=[]
   for s,r in enumerate(row):
    ankle=om.MPoint(*r['ankle'])*om.MMatrix(r['point']).inverse()*om.MMatrix(goals[i][s])
    rel.append(list(om.MVector(ankle.x,ankle.y,ankle.z)-om.MVector(*r['hip'])))
   payload['relative'].append(rel);payload['angles'].append(sample(data['knee_bend'],i) if data.get('knee_bend') else [r['angle'] for r in row]);payload['lengths'].append([r['lengths'] for r in row])
   for s,r in enumerate(row):
    if (i,s) in hop and hop[i,s][-1]:
     a,b=r['lengths']
     distance=sum(v*v for v in rel[s])
     payload['angles'][-1][s]=math.acos(max(-1.,min(1.,(distance-a*a-b*b)/(2*a*b))))
  stance=depth_offsets=None
  if guide and not hop and data.get('stationary_support'):
   if iteration==0:
    from .stance_projection import calibrate
    stationary=calibrate(data,rows,payload,mapping)
   stance=support_stance.center(payload,stationary,mapping)
   if not stance and stationary is not data['stationary_support']:
    stationary=data['stationary_support']
    stance=support_stance.center(payload,stationary,mapping)
  if data.get('weight_transfer') and mapping is not None and not stance:
   reserved=[(i,0) in hop or (i,1) in hop or (i,0) in rolling or (i,1) in rolling for i in range(N)]
   if guide and data.get('support_phases') and not hop and not data.get('stationary_support'):
    segment=support_stance.mid_take(payload,data['support_phases'],mapping,data['fps'],len(data['world']))
    if segment:
     stance=segment[:2]
     reserved=[a or b for a,b in zip(reserved,segment[2])]
   depth_offsets=weight_transfer.fit(data,payload,rows,states,mapping,reserved)
  src=folder/('input_%d.json'%iteration);out=folder/('output_%d.json'%iteration);src.write_text(json.dumps(payload))
  with (folder/('solver_%d.log'%iteration)).open('w') as log:
   process=subprocess.Popen([str(GEM_PYTHON),str(ROOT/'mha_reference/fit_contact_posture.py'),str(src),str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   try:
    while process.poll() is None:check();time.sleep(.05)
   except BaseException:
    if process.poll() is None:process.terminate();process.wait()
    raise
  if process.returncode:
   reason=(folder/('solver_%d.log'%iteration)).read_text(errors='replace')[-1000:]
   raise ContactError() from RuntimeError(reason)
  fit=json.loads(out.read_text());shift=max(shift,fit['max_shift'])
  if stance:
   offsets,planes=stance
   for i,delta in enumerate(offsets):
    fit['offsets'][i]=[a+b for a,b in zip(fit['offsets'][i],delta)]
    for leg,plane in zip(rows[i],planes[i]):
     if plane:leg['stance']=plane
  if depth_offsets:
   for i,delta in enumerate(depth_offsets):
    fit['offsets'][i]=[a+b for a,b in zip(fit['offsets'][i],delta)]
  lift=fit.get('foot_lift') or [[0.,0.]]*N
  swivel=pivot_swivels(rows,goals,states,data,fps,fit,lift,rolling) if guide and not hop else {}
  for i,f in enumerate(range(start,end+1)):
   check();c.currentTime(f,update=True)
   m=list(rootm[i])
   for axis in range(3):m[12+axis]+=fit['offsets'][i][axis]
   writer.translate(f,pelvis,m,.0001)
   for s,limb in enumerate(limbs):
    goal=list(goals[i][s])
    goal[13]+=lift[i][s]
    if stance and stationary and 'anchor' in stationary:
     for axis,value in enumerate(stationary['anchor']):goal[12+axis]+=value if s==0 else -value
    if depth_offsets and states[i][s]==0:
     for axis,value in enumerate(depth_offsets[i]):goal[12+axis]+=value
    weight=knee_weight(states,i,payload['angles'][i][s],fps) if guide else 0.
    toe=(rows[i][s]['ball'],weight) if weight else None
    full_goal=leg_targets(limb,goal,rows[i][s]['reference'],swivel=swivel.get((i,s),0.),toe_guide=toe,hop_guide=hop.get((i,s)),stance=rows[i][s].get('stance'))
    writer.leg(f,limb,full_goal,.001)
  final=[];error=0.
  for i,f in enumerate(range(start,end+1)):
   check();c.currentTime(f,update=True);low=heights(shapes);final.append([low[k]-floor for k in keys])
   for s,limb in enumerate(limbs):
    wanted=margin if states[i][s]>0 else max(margin,desired[i][s]*clearance_scale)+lift[i][s]
    delta=wanted-final[i][s];error=max(error,abs(delta));goals[i][s][13]+=delta
  if error<.15*unit and min(min(row) for row in final)>-.015*unit:break
 else:raise ContactError() from ValueError('Sole height error %.4f cm' % (error/unit))
 from .support_keys import refine
 subframes=refine(layer,target,pelvis,events,states,start,end,shapes,floor,unit,cancelled,
                  source_states=contact_states,source_fps=data['fps'],scene_fps=fps,roll_samples=roll_samples)
 after=0.
 for e in events:
  s=keys.index(e['limb']);anchor=None
  for f in range(e['start'],e['end']+1):
   c.currentTime(f,update=True)
   if states[f-start][s]==2:
    p=om.MPoint(*e['heel_local'])*om.MMatrix(c.xform(limbs[s]['joints'][2],q=True,ws=True,m=True))
    after=max(after,math.hypot(p.x-e['heel_anchor'][0],p.z-e['heel_anchor'][2]));continue
   p=c.xform(rows[f-start][s]['ball_node'],q=True,ws=True,t=True)
   if anchor is None:anchor=p
   after=max(after,math.hypot(p[0]-anchor[0],p[2]-anchor[2]))
 if after>.08*unit:raise ContactError() from ValueError('Support point drift %.4f cm' % (after/unit))
 report=dict(posture=dict(max_shift=shift,method='Bounded correction only; captured flight is preserved'),contacts=dict(holds=len(events),before=before,after=after,intervals=events,pivot='forefoot',metric='horizontal pivot displacement during observed support'),soles=dict(status='verified',min_before=min(min(x) for x in initial),min_after=min(min(x) for x in final),clearance_error=error,iterations=iteration+1,diagnostics=str(folder)))
 if data.get('weight_transfer'):
  report['soles']['load']=weight_transfer.summary(data,payload,rows,states,mapping,fit,unit,
      offsets if stance else None,depth_offsets,stationary if stance else None,final,pivots)
 if jump:report['soles']['jump_balance']=jump
 if swivel:report['soles']['pivot_knees']=dict(samples=len(swivel),max_degrees=math.degrees(max(map(abs,swivel.values()))))
 if rolls:report['soles']['heel_rolls']=[dict(side=s,first_source=a,last_source=b-1) for s,a,b in rolls]
 if pivots:report['soles']['inferred_pivots']=pivots
 if separation:report['soles']['opening_offset_cm']=separation
 if hop:report['soles']['hop_frames']=len({i for i,s in hop})
 report['soles']['fk']={'direct':writer.accepted,'numeric':writer.fallback}
 report['soles']['subframes']=subframes
 report['soles']['airborne_reach_adjustments']=clearance_adjustments
 if available or different_proportions or fit.get('rest_shift'):
  report['posture'].update(method='Neutral leg proportions and bounded free-foot height',
      rest_shift_cm=fit.get('rest_shift',0.)/unit,leg_scale=different_proportions,
      max_flight_adjustment_cm=max(abs(v) for pair in lift for v in pair)/unit)
 (folder/'verification.json').write_text(json.dumps(dict(report=report,initial=initial,final=final,desired=desired,states=states),indent=2))
 return report
