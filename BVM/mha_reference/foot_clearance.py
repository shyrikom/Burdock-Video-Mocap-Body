"""Constrain evaluated soles; keep planted anchors and free-leg body motion."""
import json,math,subprocess,time,uuid

def correct(layer,target,pairs,events,start,end,shapes,floor,cancelled=None):
 import maya.cmds as c
 import maya.api.OpenMaya as om
 from .adapter import solve
 from .paths import ROOT,GEM_PYTHON,RETARGET_CACHE
 from .sole_surface import heights
 if not shapes or not events or end-start<3:return dict(status='unavailable',reason='No skinned soles or no flat support')
 keys=sorted(k for k in target['limbs'] if k.startswith('leg.') and target['limbs'][k].get('contact'));limbs=[target['limbs'][k] for k in keys]
 pelvis=next(p['target'] for p in pairs if p.get('role') in ('pelvis','pelvis.position') and p.get('translation'))
 fps=om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit());folder=RETARGET_CACHE/('soles_'+uuid.uuid4().hex[:10]);folder.mkdir(parents=True)
 def check():
  if cancelled and cancelled():raise ValueError('Перенос отменён.')
 def pos(m):return om.MVector(*list(m)[12:15])
 def external(script,payload,name):
  source=folder/(name+'_input.json');output=folder/(name+'_output.json');source.write_text(json.dumps(payload),encoding='utf-8')
  with (folder/(name+'.log')).open('w',encoding='utf-8') as log:
   process=subprocess.Popen([str(GEM_PYTHON),str(ROOT/'mha_reference'/script),str(source),str(output)],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   try:
    while process.poll() is None:check();time.sleep(.05)
   except BaseException:
    if process.poll() is None:process.terminate();process.wait()
    raise
  if process.returncode:raise ValueError('Не удалось согласовать подошву и пол: '+(folder/(name+'.log')).read_text(encoding='utf-8',errors='replace')[-1400:])
  return json.loads(output.read_text())
 samples=[];initial=[];rootmatrices=[];scale=0.
 for frame in range(start,end+1):
  check();c.currentTime(frame,update=True);rootmatrices.append(c.xform(pelvis,q=True,ws=True,m=True));row=[];low=heights(shapes);initial.append([low[k] for k in keys])
  for limb in limbs:
   h,k,a=[om.MMatrix(c.xform(n,q=True,ws=True,m=True)) for n in limb['joints']];point=om.MMatrix(c.xform(limb['point'],q=True,ws=True,m=True));u=pos(k)-pos(h);v=pos(a)-pos(k);lengths=[u.length(),v.length()];angle=math.acos(max(-1.,min(1.,u.normal()*v.normal())));row.append(dict(hip=list(pos(h)),ankle=list(pos(a)),point=list(point),lengths=lengths,angle=angle));scale=max(scale,sum(lengths))
  samples.append(row)
 margin=scale*.0007;required=[[max(0.,floor+margin-h) for h in row] for row in initial];lifts=[[0.]*len(keys) for _ in samples];current=initial;max_shift=0.;max_error=0.
 intervals=[dict(side=keys.index(e['limb']),start=e['start']-start,end=e['end']-start) for e in events]
 # Pelvis following must not switch off in a one-frame hole between holds.
 # A separate C2 support envelope preserves every flat sample and releases
 # the free leg smoothly even when the original contact fade had no room.
 def envelope(frame,event):
  distance=max(event['start']-frame,frame-event['end'],0);u=min(1.,distance/max(2,round(fps*.20)))
  return 1-u*u*u*(10-15*u+6*u*u)
 weights=[[max([envelope(frame,e) for e in events if e['limb']==key]+[0.]) for key in keys] for frame in range(start,end+1)]
 for iteration in range(4):
  if min(h-floor for row in current for h in row)>=margin*.5:break
  if iteration==3:raise ValueError('Проверка поверхности стоп не сошлась; перенос отменён.')
  for i,row in enumerate(current):
   for side,h in enumerate(row):required[i][side]=max(required[i][side],lifts[i][side]+floor+margin-h)
  lift=external('fit_sole_lift.py',dict(need=required,scale=scale,fps=fps,events=intervals),'lift_'+str(iteration));lifts=lift['lifts']
  payload=dict(relative=[],weights=[],anchors=[],angles=[],lengths=[],trajectory=[m[12:15] for m in rootmatrices],fps=fps,allow_first_shift=True,fixed_foot_targets=True,sole_mode=True)
  for i,row in enumerate(samples):
   relative=[]
   for side,sample in enumerate(row):
    v=[a-b for a,b in zip(sample['ankle'],sample['hip'])];v[1]+=lifts[i][side];relative.append(v)
   payload['relative'].append(relative);payload['weights'].append(weights[i]);payload['anchors'].append([0]*len(keys));payload['angles'].append([s['angle'] for s in row]);payload['lengths'].append([s['lengths'] for s in row])
  fit=external('fit_contact_posture.py',payload,'posture_'+str(iteration));max_shift=max(max_shift,fit['max_shift'])
  for i,frame in enumerate(range(start,end+1)):
   check();c.currentTime(frame,update=True)
   def write(plug,value):c.setKeyframe(plug,time=frame,value=value,animLayer=layer,inTangentType='linear',outTangentType='linear');c.currentTime(frame,update=True)
   matrix=list(rootmatrices[i])
   for axis in range(3):matrix[12+axis]+=fit['offsets'][i][axis]
   solve([pelvis+'.translate'+a for a in 'XYZ'],{pelvis:matrix},writer=write,position_only=True,tolerance=.0001,iterations=12)
   for side,limb in enumerate(limbs):
    goal=list(samples[i][side]['point']);goal[13]+=lifts[i][side]
    for axis in range(3):goal[12+axis]+=(1-weights[i][side])*fit['offsets'][i][axis]
    plugs=[node+'.rotate'+axis for node in limb['controls'] for axis in 'XYZ']
    residual=solve(plugs,{limb['point']:goal},writer=write,tolerance=.001,iterations=100,strict=False)
    if residual and residual>.001:solve(plugs,{limb['point']:goal},writer=write,tolerance=.001,iterations=150,central=True,damping=1e-8)
  current=[]
  for i,frame in enumerate(range(start,end+1)):
   check();c.currentTime(frame,update=True);low=heights(shapes);current.append([low[k] for k in keys])
   for side,limb in enumerate(limbs):
    expected=list(samples[i][side]['point']);expected[13]+=lifts[i][side]
    for axis in range(3):expected[12+axis]+=(1-weights[i][side])*fit['offsets'][i][axis]
    actual=c.xform(limb['point'],q=True,ws=True,m=True);max_error=max(max_error,max(abs(a-b) for a,b in zip(actual,expected)))
  if max_error>.004:raise ValueError('Коррекция подошвы изменила траекторию стопы; перенос отменён.')
 minimum=min(h-floor for row in current for h in row)
 if minimum<-scale*.00002:raise ValueError('Подошва пересекает пол после коррекции; перенос отменён.')
 report=dict(status='verified',floor=floor,min_before=min(h-floor for row in initial for h in row),min_after=minimum,max_foot_lift=max(max(row) for row in lifts),max_pelvis_shift=max_shift,foot_matrix_error=max_error,iterations=iteration,diagnostics=str(folder))
 (folder/'verification.json').write_text(json.dumps(dict(report=report,initial=initial,final=current,lifts=lifts),indent=2),encoding='utf-8')
 return report
