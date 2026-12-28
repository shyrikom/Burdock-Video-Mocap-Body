"""Offline leg trajectories with fixed contact anchors and anatomical knee hinges.

Free ankles use a constrained cubic-jerk fit. Knee planes are estimated with
bend-dependent confidence; nearly straight legs cannot define a reliable pole.
Thigh and shin frames share a hinge axis instead of inheriting framewise twist.
"""
import sys,os,json
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1];ROOT=Path(os.environ['MHA_JOB_DIR']);sys.path.insert(0,str(PACKAGE))
import numpy as np,torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from reference_pose.grip import world_fk,set_world
from reference_pose.temporal import smooth_positions,smooth_rotations
clip=os.environ.get('MHA_REFERENCE_CLIP','run');f=ROOT/'demo'/clip;old=f/'support_baseline';p=dict(np.load(old/'final_parameters.npz'));d=dict(np.load(f/'native_cache.npz'));s=dict(np.load(old/'support.npz'));m=json.loads((f/'manifest.json').read_text(encoding='utf-8'));fps=m['fps'];q=p['poses'].copy();t=p['translation'].copy();N=len(t)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def fit(values,weight,penalty,order=3,fixed=None):
 D=np.diff(np.eye(N),n=order,axis=0);A=np.diag(weight)+penalty*(fps/25)**(order*2)*(D.T@D);b=weight[:,None]*values
 if fixed is None:return np.linalg.solve(A,b)
 free=~fixed;result=values.copy();result[free]=np.linalg.solve(A[np.ix_(free,free)],b[free]-A[np.ix_(free,fixed)]@values[fixed]);return result
# run_jump already smooths the body rotations. Filtering the upper body a
# second time attenuates the captured preparation and landing response.
w=np.array([world_fk(a,b,d) for a,b in zip(q,t)]);observed_world=d['transforms'];rest=world_fk(np.tile(np.eye(3),(77,1,1)),np.zeros(3),d);targets=s['targets_final'].copy();oldtargets=targets.copy()
original_t=t.copy();speed=np.linalg.norm(np.gradient(smooth_positions(t,fps,.20),axis=0),axis=-1)*fps;motion=np.clip((speed-.12)/.3,0,1)
for side in range(2):targets[:,side]=fit(targets[:,side],np.ones(N),.02,fixed=s['state'][:,side]>0)
poles=[];bend=[];bend_signs=[];resthinge=unit(rest[73,:3,3]-rest[68,:3,3])
for side,(h,k,a) in enumerate([(68,69,70),(73,74,75)]):
 # The support solve may already have extended a knee to reach its anchor.
 # Its result is not an observation: use pre-contact image reconstruction for
 # both the flexion target and the knee-plane evidence.
 upper=observed_world[:,k,:3,3]-observed_world[:,h,:3,3];lower=observed_world[:,a,:3,3]-observed_world[:,k,:3,3];angle=np.arccos(np.clip((unit(upper)*unit(lower)).sum(1),-1,1));bend.append(angle)
 axis=unit(observed_world[:,a,:3,3]-observed_world[:,h,:3,3]);pole=unit(upper-axis*(upper*axis).sum(1)[:,None]);local=np.einsum('tji,tj->ti',observed_world[:,1,:3,:3],pole)
 expected=np.einsum('tij,j->ti',w[:,1,:3,:3],rest[1,:3,:3].T@resthinge)
 prior=unit(np.cross(axis,expected))
 # Calibrate the signed flexion convention from well-bent observations once
 # for the whole sequence. The rest lateral axis alone does not tell which
 # side is the front of the knee in this native model's joint convention.
 reliable=np.sin(angle)**2*(angle>np.deg2rad(25))
 bend_sign=1. if np.sum(reliable*(pole*prior).sum(1))>=0 else -1.
 bend_signs.append(bend_sign);prior*=bend_sign
 prior_local=np.einsum('tji,tj->ti',w[:,1,:3,:3],prior)
 alignment=(pole*prior).sum(1)
 confidence=np.clip(np.sin(angle)/np.sin(np.deg2rad(35)),0,1)**2
 confidence*=np.clip((alignment+.1)/.6,0,1)
 # Near extension, the measured knee plane is unobservable. Anchor it to
 # the pelvis anatomical frame instead of normalizing a noisy tiny vector.
 target=unit(local*confidence[:,None]+prior_local*(1-confidence[:,None]))
 filtered=fit(target,np.ones(N),.10,order=2);filtered=unit(filtered);poles.append(filtered)
lengths=np.array([[np.linalg.norm(d['offsets'][k]),np.linalg.norm(d['offsets'][a])] for k,a in [(69,70),(74,75)]])
from reference_pose.bend_filter import smooth_bend
observed_bend=np.stack(bend,axis=1);desired_bend=np.clip(smooth_bend(observed_bend,fps),np.deg2rad(.5),np.deg2rad(170))
desired_distance=np.sqrt(lengths[:,0]**2+lengths[:,1]**2+2*lengths[:,0]*lengths[:,1]*np.cos(desired_bend))
# Keep observed world-space foot goals through knee-plane smoothing. Solve
# the root once for all frames and both legs; no independent per-frame rescue.
height_constrained=s.get('height_constrained',s.get('floor_constrained',np.zeros((N,2),bool)))&(s['state']<=0)
for i,side in np.argwhere(height_constrained):
 depth=float(targets[i,side]@s['ground_normal']);desired=float(oldtargets[i,side]@s['ground_normal'])
 if depth<-1e-6 and desired/depth>0:targets[i,side]*=desired/depth
depth_changes=[]
transition_depth=np.zeros((N,2),dtype=bool)
evidence=f/'automatic_support.npz'
if height_constrained.any() and evidence.is_file():
 from reference_pose.swing_depth import correct as correct_swing_depth
 with np.load(evidence) as automatic:
  body_height=float(automatic.get('body_height_px',0.))
 observations=json.loads((f/'observations.json').read_text(encoding='utf-8'))
 for side,(joint,landmark) in enumerate(((70,15),(75,16))):
  points=np.array([row['xy'][landmark] for row in observations])
  scores=np.array([row['scores'][landmark] for row in observations])
  targets[:,side],events=correct_swing_depth(
      targets[:,side],observed_world[:,joint,:3,3],s['state'][:,side],height_constrained[:,side],
      points,scores,s['ground_normal'],m['focal_px'],m['image_size'],fps,float(lengths[side].sum()),body_height)
  for event in events:
   transition_depth[event['first']:event['last']+1,side]=True
   depth_changes.append(dict(side=side,source_frames=p['source_frames'][event['first']:event['last']+1].tolist(),
                             largest_depth_change_cm=event['largest_depth_change_cm']))
from reference_pose.image_support import fit_root
root_delta,root_report=fit_root(observed_world,targets,np.ones((N,2),bool),d,m)
t=d['translation'].copy()+root_delta
roll=np.zeros(N)
def frame(direction,hinge):
 u=unit(direction);v=unit(hinge-u*np.dot(hinge,u));return np.stack([u,v,np.cross(u,v)],1)
maxerror=0.
for i in range(N):
 cw=world_fk(q[i],t[i],d)
 for side,(h,k,a) in enumerate([(68,69,70),(73,74,75)]):
  if np.linalg.norm(targets[i,side]-cw[h,:3,3])>lengths[side].sum()-.001:raise ValueError('Unreachable sequence goal after root fit')
 for side,(h,k,a,toe) in enumerate([(68,69,70,71),(73,74,75,76)]):
  cw=world_fk(q[i],t[i],d);hp=cw[h,:3,3];target=targets[i,side];axis=unit(target-hp);dist=np.linalg.norm(target-hp);l1,l2=lengths[side];dist=np.clip(dist,abs(l1-l2)+1e-8,l1+l2-1e-8);along=(l1*l1-l2*l2+dist*dist)/(2*dist);height=np.sqrt(max(0.,l1*l1-along*along));pole=cw[1,:3,:3]@poles[side][i];pole=unit(pole-axis*np.dot(axis,pole));kp=hp+axis*along+pole*height
  hinge=bend_signs[side]*unit(np.cross(kp-hp,target-kp));expected=cw[1,:3,:3]@rest[1,:3,:3].T@resthinge
  # Do not flip an unoriented axis against a hemisphere test per frame:
  # that changes both skin frames by 180 degrees at the sign boundary.
  ur=frame(kp-hp,hinge)@frame(rest[k,:3,3]-rest[h,:3,3],resthinge).T@rest[h,:3,:3];lr=frame(target-kp,hinge)@frame(rest[a,:3,3]-rest[k,:3,3],resthinge).T@rest[k,:3,:3]
  set_world(q[i],cw,h,ur,d);cw=world_fk(q[i],t[i],d);set_world(q[i],cw,k,lr,d);cw=world_fk(q[i],t[i],d);set_world(q[i],cw,a,s['foot_rot'][i,side],d);cw=world_fk(q[i],t[i],d);set_world(q[i],cw,toe,s['toe_rot'][i,side],d);cw=world_fk(q[i],t[i],d);maxerror=max(maxerror,float(np.linalg.norm(cw[a,:3,3]-target)))
p['poses']=q;p['translation']=t;s['targets']=targets;s['targets_final']=targets;s['transition_depth']=transition_depth;np.savez_compressed(f/'support_parameters.npz',**p);np.savez_compressed(f/'support.npz',**s)
report=dict(method=__doc__,root_fit=root_report,added_pelvis_roll_deg=float(np.degrees(np.abs(roll)).max()),bend_filter_max_change_deg=float(np.degrees(np.abs(desired_bend-observed_bend)).max()),sequence_bend_sign=bend_signs,contact_targets_identical=bool(np.array_equal(targets[s['state']>0],oldtargets[s['state']>0])),ankle_change_max_mm=float(np.linalg.norm(targets-oldtargets,axis=-1).max()*1000),root_change_max_mm=float(np.linalg.norm(t-original_t,axis=-1).max()*1000),max_ik_error_mm=maxerror*1000)
report['support_transition_depth']=depth_changes
(f/'hinge_stabilization_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
