import os
from pathlib import Path
import sys,json
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR']);sys.path.insert(0,str(PACKAGE))
from reference_pose.trajectory import bridge_unobserved_depth,fit_translation
f=ROOT/'demo'/os.environ.get('MHA_REFERENCE_CLIP','run');m=json.loads((f/'manifest.json').read_text(encoding='utf-8'));observations=json.loads((f/'observations.json').read_text(encoding='utf-8'))
with np.load(f/'after/geometry.npz') as cache:
 g=dict(cache)
frames=g['source_frames']
t=g['translations'] if 'translations' in g else np.stack([np.load(f/'after'/f'pose_{int(i):04d}.npz')['translation'] for i in frames])
j=g['joints_camera'];local=j-t[:,None]
public_ids=np.array([13,41,14,42,15,43,68,73,69,74,70,75]);idx=public_ids-1;obsids=np.arange(5,17)
uv=np.array([r['xy'] for r in observations])[:,obsids];scores=np.array([r['scores'] for r in observations])[:,obsids];confidence=np.clip((scores-1.5)/4,0,1)
# Published RTMW response strengths are uncalibrated; use only as relative weights.
focal=m['focal_px'];center=np.array(m['image_size'])/2
initial=t
if (f/'image_translation_initial.npz').exists():
 seed=np.load(f/'image_translation_initial.npz')
 if bool(seed.get('enabled',True)):
  initial=seed['translation'];confidence=np.clip((scores-1.5)/3,0,1)
torso=[0,1,6,7]
initial,depth_strength=bridge_unobserved_depth(local[:,idx[torso]],uv[:,torso],scores[:,torso],
                                              initial,focal,center,m['fps'])
refined,solve=fit_translation(local[:,idx],uv,confidence,initial,focal,center,m['fps'],depth_strength)
delta=refined-t;out=f/'trajectory';out.mkdir(exist_ok=True)
fitted=dict(joints_camera=j+delta[:,None],source_frames=frames)
if 'vertices_camera' in g:
 fitted['vertices_camera']=g['vertices_camera']+delta[:,None]
np.savez(out/'geometry.npz',**fitted)
np.savez_compressed(out/'translation.npz',before=t,after=refined,source_frames=frames)
report={'solve':solve,'warning':'Image-fit and continuity diagnostics, not world-space or pose accuracy. No contact lock yet. Local rotations and geometry are identical to after-stage.'}
report['bridged_depth_frames']=frames[depth_strength>0].tolist()
for name,trans in [('before',t),('after',refined)]:
 xyz=local[:,idx]+trans[:,None];projected=xyz[:,:,:2]/xyz[:,:,2:]*focal+center;err=np.linalg.norm(projected-uv,axis=-1)
 report[name]=dict(image_error_median_px=float(np.median(err[confidence>.3])),image_error_mean_px=float(np.mean(err[confidence>.3])),translation_jerk_rms=float(np.sqrt(np.mean(np.diff(trans,n=3,axis=0)**2))))
report['max_translation_change_cm']=float(np.linalg.norm(delta,axis=-1).max()*100)
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
