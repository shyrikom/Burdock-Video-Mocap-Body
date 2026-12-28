"""Resolve low-flexion knee-plane ambiguity from native joint orientations.

Only the swivel about the hip-to-ankle axis is fitted. Root, leg lengths,
ankle/toe world transforms and upper body remain fixed. This is an anatomical
and image fit, with no temporal low-pass or per-clip frame annotations.
"""
import os,sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from reference_pose.grip import world_fk,set_world

def unit(v):return v/max(np.linalg.norm(v),1e-12)
def frame(v,normal):
 x=unit(v);y=unit(normal-x*np.dot(x,normal));return np.stack([x,y,np.cross(x,y)],1)

def refine(folder):
 f=Path(folder);d=dict(np.load(f/'native_cache.npz'));p=dict(np.load(f/'final_parameters.npz'))
 m=json.loads((f/'manifest.json').read_text());obs=json.loads((f/'observations.json').read_text())
 q=p['poses'].copy();t=p['translation'];w=np.array([world_fk(a,b,d) for a,b in zip(q,t)])
 native=d['transforms'];rest=world_fk(np.tile(np.eye(3),(q.shape[1],1,1)),np.zeros(3),d)
 resthinge=unit(rest[73,:3,3]-rest[68,:3,3]);focal=m['focal_px'];center=np.array(m['image_size'])/2
 before=[];after=[];changes=[]
 for side,(h,k,a,toe,ob) in enumerate([(68,69,70,71,13),(73,74,75,76,14)]):
  rows=[]
  upper=w[:,k,:3,3]-w[:,h,:3,3];lower=w[:,a,:3,3]-w[:,k,:3,3]
  normals=np.cross(upper,lower)
  anatomical=np.einsum('nij,j->ni',w[:,h,:3,:3],rest[h,:3,:3].T@resthinge)
  sign=1. if np.sum(anatomical*normals)>=0 else -1.
  for i in range(len(q)):
   hp,kp,ap=w[i,[h,k,a],:3,3];u=kp-hp;v=ap-kp
   axis=unit(ap-hp);along=np.dot(u,axis);height=np.linalg.norm(u-axis*along)
   normal=unit(np.cross(u,v))
   if height<1e-8:
    normal=unit(w[i,h,:3,:3]@rest[h,:3,:3].T@resthinge)*sign
    normal=unit(normal-axis*np.dot(axis,normal))
    pole=unit(np.cross(axis,normal))
   else:pole=unit(u-axis*along)
   bend=np.arccos(np.clip(np.dot(unit(u),unit(v)),-1,1))
   # World rotation of a nearly straight joint still supplies roll evidence
   # when the tiny positional bend vector becomes ill-conditioned.
   predicted=sum(native[i,j,:3,:3]@rest[j,:3,:3].T@resthinge for j in (h,k))
   predicted=unit(predicted-axis*np.dot(axis,predicted))
   # The native model's axis sign is calibrated by the existing anatomical
   # mapping, not by a per-frame dot-product hemisphere flip.
   target_normal=predicted*sign
   observed=np.array(obs[i]['xy'][ob]);score=np.clip((obs[i]['scores'][ob]-1.5)/3,0,1)
   position_sigma=max(.008,6.*abs(kp[2])/focal)
   def candidate(theta):
    pp=pole*np.cos(theta)+np.cross(axis,pole)*np.sin(theta)
    knee=hp+axis*along+height*pp
    nn=normal*np.cos(theta)+np.cross(axis,normal)*np.sin(theta)
    return knee,nn
   def objective(theta):
    knee,nn=candidate(theta);projection=knee[:2]/knee[2]*focal+center
    image=score*2*(np.sqrt(1+np.sum(((projection-observed)/6)**2))-1)
    orientation=np.sum((nn-target_normal)**2)/np.deg2rad(15)**2
    # A bend plane is strongly observed when the knee is far from the
    # hip-ankle axis. The same positional uncertainty permits more swivel
    # only as that lever arm vanishes; no angle threshold switches terms.
    prior=np.sum(((knee-kp)/position_sigma)**2)
    return image+orientation+prior
   theta=minimize_scalar(objective,bounds=(-1.2,1.2),method='bounded',options=dict(xatol=1e-9)).x
   knee,nn=candidate(theta)
   ur=frame(knee-hp,nn)@frame(u,normal).T@w[i,h,:3,:3]
   kr=frame(ap-knee,nn)@frame(v,normal).T@w[i,k,:3,:3]
   cw=world_fk(q[i],t[i],d);set_world(q[i],cw,h,ur,d)
   cw=world_fk(q[i],t[i],d);set_world(q[i],cw,k,kr,d)
   for j in (a,toe):
    cw=world_fk(q[i],t[i],d);set_world(q[i],cw,j,w[i,j,:3,:3],d)
   before.append(float(np.linalg.norm(kp[:2]/kp[2]*focal+center-observed)))
   after.append(float(np.linalg.norm(knee[:2]/knee[2]*focal+center-observed)))
   rows.append(dict(frame=i,bend_deg=float(np.degrees(bend)),swivel_change_deg=float(np.degrees(theta)),image_before_px=before[-1],image_after_px=after[-1]))
  changes.append(rows)
 new=np.array([world_fk(a,b,d) for a,b in zip(q,t)])
 ankle_error=float(np.max(np.abs(new[:,[70,71,75,76]]-w[:,[70,71,75,76]])))
 assert ankle_error<1e-6,ankle_error
 report=dict(method=__doc__,ankle_transform_max_error=ankle_error,root_unchanged=bool(np.array_equal(t,p['translation'])),before_median_px=float(np.median(before)),after_median_px=float(np.median(after)),before_p95_px=float(np.percentile(before,95)),after_p95_px=float(np.percentile(after,95)),steps={})
 for j in (68,69,73,74):
  report['steps'][str(j)]={label:dict(max_deg=float(np.degrees(Rotation.from_matrix(v[1:,j,:3,:3]@v[:-1,j,:3,:3].transpose(0,2,1)).magnitude()).max()),p95_deg=float(np.percentile(np.degrees(Rotation.from_matrix(v[1:,j,:3,:3]@v[:-1,j,:3,:3].transpose(0,2,1)).magnitude()),95))) for label,v in [('before',w),('after',new)]}
 p['poses']=q;np.savez_compressed(f/'support_parameters.npz',**p)
 (f/'knee_plane_report.json').write_text(json.dumps(report,indent=2));(f/'knee_plane_frames.json').write_text(json.dumps(changes))
 print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':refine(Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body'))
