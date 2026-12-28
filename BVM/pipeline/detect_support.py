import os
import sys,json
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR']);sys.path.insert(0,str(PACKAGE))
import numpy as np
from reference_pose.grip import world_fk
from reference_pose.contact import offsets_from_world
from reference_pose.automatic_support import FloorUnavailable,detect_support,runs

def load(clip):
 f=ROOT/'demo'/clip;d=dict(np.load(f/'native_cache.npz'));w=d['transforms'];m=json.loads((f/'manifest.json').read_text(encoding='utf-8'))
 if 'offsets' not in d:d['offsets']=offsets_from_world(w[0],d['parents']);np.savez_compressed(f/'native_cache.npz',**d)
 with np.load(f/'seed_geometry.npz') as seed:
  v=seed['vertices_camera'];seed_world=seed['transforms']
 # The vertex pass evaluates float32 FK afresh. A few micrometres of
 # round-off, even on joints unrelated to the feet, do not invalidate it.
 if not np.allclose(seed_world,w[0],rtol=0.,atol=1e-5):
  raise ValueError('Положение костей при расчёте подошвы расходится с исходным скелетом.')
 weights=np.load(f/'skinning.npz')['weights'];names=json.loads((f/'skin_joint_names.json').read_text(encoding='utf-8'))
 proxy=[];sole_ids=[];toe_ids=[]
 for side,(foot,toe) in enumerate([(70,71),(75,76)]):
  prefix=['Left','Right'][side];fc=[i for i,k in enumerate(names) if k.startswith(prefix+'Foot')];tc=[i for i,k in enumerate(names) if k.startswith(prefix+'Toe')]
  ids=np.flatnonzero(weights[:,fc+tc].sum(1)>.7);tids=np.flatnonzero(weights[:,tc].sum(1)>.65);sole_ids.append(ids);toe_ids.append(tids)
  tp=np.isin(ids,tids);proxy.append(((v[ids[~tp]]-seed_world[foot,:3,3])@seed_world[foot,:3,:3],(v[ids[tp]]-seed_world[toe,:3,3])@seed_world[toe,:3,:3]))
 rest=world_fk(np.tile(np.eye(3),(77,1,1)),np.zeros(3),d)
 rows=json.loads((f/('observations.json' if (f/'observations.json').exists() else 'observations_raw.json')).read_text(encoding='utf-8'));xy=np.array([x.get('xy',x.get('body_xy')) for x in rows]);scores=np.array([x.get('scores',x.get('body_scores')) for x in rows])
 return f,d,m,w,rest,proxy,sole_ids,toe_ids,xy,scores

def save(f,result,**details):
 config=result.pop('config');method=result.pop('calibration_method');np.savez_compressed(f/'automatic_support.npz',**result)
 report=dict(config=config,ground_normal=result['ground_normal'].tolist(),ground_offset=float(result['ground_offset']),states={side:{name:[[int(a),int(b-1)] for a,b in runs(result['state'][:,s]==value)] for name,value in [('unknown',-1),('free',0),('toe',1),('heel',2),('flat',3)]} for s,side in enumerate(['left','right'])},manual_frame_labels=False,scope=__import__('reference_pose.automatic_support',fromlist=['']).__doc__)
 report.update(status='estimated',calibration_method=method,image_recovered_frames=np.flatnonzero(result['image_recovered'].any((1,2))).tolist(),unexplained_quiet_frames=result['unexplained_quiet'].tolist(),**details)
 (f/'automatic_support_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 return report

if __name__=='__main__':
 for clip in [os.environ.get('MHA_REFERENCE_CLIP','run')]:
  f,d,m,w,rest,proxy,sole_ids,toe_ids,xy,scores=load(clip)
  from reference_pose.scene_gravity import estimate
  rows=json.loads((f/'observations.json').read_text())
  motion=f/'camera_motion_report.json'
  static=motion.is_file() and json.loads(motion.read_text(encoding='utf-8')).get('status')=='stationary'
  gravity,gravity_report=estimate(f,m,rows,allow_roll_only=static)
  if gravity is None:
   from reference_pose.painted_floor import estimate as estimate_painted_floor
   gravity, markings = estimate_painted_floor(m, rows)
   gravity_report['painted_floor'] = markings
   if gravity is not None:
    gravity_report.update(accepted=True, normal=gravity.tolist(), method=markings['method'])
  if gravity is None:
   from reference_pose.mat_floor import estimate as estimate_mat
   gravity, mat = estimate_mat(m,rows)
   gravity_report['exercise_mat'] = mat
   if gravity is not None:
    gravity_report.update(accepted=True,normal=gravity.tolist(),method=mat['method'])
  (f/'scene_gravity_report.json').write_text(json.dumps(gravity_report,indent=2))
  try:
   result=detect_support(xy,scores,w,rest,proxy,d['offsets'],m['fps'],ground_normal=gravity)
   if gravity_report.get('method')=='rectangular_exercise_mat':
    from reference_pose.mat_floor import kneeling_height
    with np.load(f/'seed_geometry.npz') as seed, np.load(f/'skinning.npz') as skin:
     names=json.loads((f/'skin_joint_names.json').read_text(encoding='utf-8'))
     height=kneeling_height(w,rest,seed['vertices_camera'],skin['weights'],names,xy,scores,result)
    if height is not None:
     gravity_report['knee_based_height_change_mm']=1000*(height-float(result['ground_offset']))
     result=detect_support(xy,scores,w,rest,proxy,d['offsets'],m['fps'],
                           ground_normal=gravity,ground_height=height)
     (f/'scene_gravity_report.json').write_text(json.dumps(gravity_report,indent=2),encoding='utf-8')
  except FloorUnavailable as reason:
   estimate_floor = None
   if gravity is None:
    from reference_pose.quadruped_floor import estimate as estimate_quadruped
    leg = np.median([np.linalg.norm(d['offsets'][a])+np.linalg.norm(d['offsets'][b])
                     for a,b in ((69,70),(74,75))])
    with np.load(f/'seed_geometry.npz') as seed, np.load(f/'skinning.npz') as skin:
     names = json.loads((f/'skin_joint_names.json').read_text(encoding='utf-8'))
     estimate_floor = estimate_quadruped(w,seed['vertices_camera'],skin['weights'],names,
                                         proxy,xy,scores,m['fps'],leg)
   if estimate_floor is None:
    report=dict(status='unavailable',reason=str(reason))
    (f/'automatic_support_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(clip,json.dumps(report),flush=True)
    continue
   gravity,height,evidence = estimate_floor
   result=detect_support(xy,scores,w,rest,proxy,d['offsets'],m['fps'],
                         ground_normal=gravity,ground_height=height)
   gravity_report.update(accepted=True, normal=gravity.tolist(), **evidence)
   (f/'scene_gravity_report.json').write_text(json.dumps(gravity_report,indent=2),encoding='utf-8')
  print(clip,json.dumps(save(f,result,orientation_source=gravity_report.get('method','stationary_feet'))),flush=True)
