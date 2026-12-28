"""Image fitting after support: fixed ankles, rigid legs, coherent torso/head.

The observed knee is fitted on its two-bone reach circle rather than moved
independently. Floor targets and foot world rotations are never optimized.
"""
import os,sys,json
from pathlib import Path
import numpy as np,torch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from reference_pose.grip import world_fk,set_world
torch.set_num_threads(4);dtype=torch.float64
f=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
d=dict(np.load(f/'native_cache.npz'));p=dict(np.load(f/'final_parameters.npz'));s=dict(np.load(f/'support.npz'));m=json.loads((f/'manifest.json').read_text());obs=json.loads((f/'observations.json').read_text())
q=p['poses'].copy();t=p['translation'].copy();N=len(q);fps=m['fps'];base=np.array([world_fk(a,b,d) for a,b in zip(q,t)])
selected=[1,2,3,4,5,6,7,12,13,14,40,41,42]
joints=[13,14,15,41,42,43,68,69,70,73,74,75,10,11];observations=[5,7,9,6,8,10,11,13,15,12,14,16,1,2]
xy=np.array([r['xy'] for r in obs]);scores=np.array([r['scores'] for r in obs]);uv=xy[:,observations]
weights=np.clip((scores[:,observations]-1.5)/3.,0,1);weights[:,-2:]*=.8
weights[:,[7,10]]*=3.;weights[:,[6,9,12,13]]*=1.5
hidden_by_torso=np.zeros((N,2,2),dtype=bool)
mesh_path=f/'solved/geometry.npz'
skin_path=f/'skinning.npz'
if mesh_path.is_file() and skin_path.is_file():
 from reference_pose.arm_visibility import ARM_CHAINS,hidden_arm_observations,torso_faces
 with np.load(mesh_path) as geometry,np.load(skin_path) as skin:
  if not np.array_equal(geometry['source_frames'],p['source_frames']):raise ValueError('Torso surface and tracked hands use different source frames')
  faces=torso_faces(np.asarray(json.loads((f/'topology.json').read_text(encoding='utf-8'))),
                    skin['weights'],json.loads((f/'skin_joint_names.json').read_text(encoding='utf-8')))
  chain=np.asarray(ARM_CHAINS)[:,1:]
  pixels=uv[:,[1,2,4,5]].reshape(N,2,2,2)
  torso_mesh=geometry['vertices_camera']
  hidden_by_torso=hidden_arm_observations(base[:,:,:3,3][:,chain],d['transforms'][:,:,:3,3][:,chain],
             pixels,torso_mesh,faces,m['focal_px'],np.asarray(m['image_size'])/2)
  for side in range(2):
   # At a cut inside an occlusion there is no observed reappearance to anchor.
   # In that case retain the original image fit up through the end of the clip.
   visible=np.flatnonzero(~hidden_by_torso[:,side,1])
   tail=visible[-1]+1 if len(visible) else 0
   hidden_by_torso[tail:,side]=False
  weights[:,[1,2,4,5]]*=~hidden_by_torso.reshape(N,4)
parents=d['parents'];needed=set(joints+selected)
for j in list(needed):
 while j>0:j=int(parents[j]);needed.add(j)
needed=sorted(needed);index={j:i for i,j in enumerate(selected)}
Q=torch.tensor(q,dtype=dtype);T=torch.tensor(t,dtype=dtype);O=torch.tensor(d['offsets'],dtype=dtype);OP=torch.tensor(d['orient_parent_t'],dtype=dtype);OR=torch.tensor(d['orient'],dtype=dtype)
chain = [(j, int(parents[j]), index.get(j), Q[:,j-1], OP[j], OR[j], O[j][:,None])
         for j in needed if j != 0]
identity = torch.eye(3, dtype=dtype)
root_basis = identity.expand(N,3,3)
root_position = torch.zeros((N,3), dtype=dtype)
UV=torch.tensor(uv,dtype=dtype);W=torch.tensor(weights,dtype=dtype);center=torch.tensor(np.array(m['image_size'])/2,dtype=dtype);focal=m['focal_px']
targets=s['targets_final'].copy();A=torch.tensor(targets,dtype=dtype)
lengths=np.array([[np.linalg.norm(d['offsets'][k]),np.linalg.norm(d['offsets'][a])] for k,a in [(69,70),(74,75)]])
L=torch.tensor(lengths,dtype=dtype)
def unit(v):return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-10)
def nunit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
oldaxis=nunit(targets-base[:,:,:3,3][:,[68,73]])
oldpole=base[:,:,:3,3][:,[69,74]]-base[:,:,:3,3][:,[68,73]];oldpole=nunit(oldpole-oldaxis*(oldpole*oldaxis).sum(-1,keepdims=True))
P=torch.tensor(oldpole,dtype=dtype);RBASE=torch.tensor(base[:,1,:3,:3],dtype=dtype)
transition_weight=None
swivel_limit=1.3
if s.get('transition_depth',np.zeros((N,2),dtype=bool)).any():
 # Near extension, rotating the knee pole can produce a large axial turn
 # from a tiny change in an image landmark. Keep the transported hinge
 # from the support solve while the adjusted ankle leaves toe support.
 changed=s['transition_depth']
 context=changed.astype(float)
 context[:-1]=np.maximum(context[:-1],changed[1:])
 context[1:]=np.maximum(context[1:],changed[:-1])
 original=d['transforms'][...,:3,3]
 upper=nunit(original[:,[69,74]]-original[:,[68,73]])
 lower=nunit(original[:,[70,75]]-original[:,[69,74]])
 bend=np.arccos(np.clip((upper*lower).sum(2),-1,1))
 small=np.clip((np.deg2rad(43)-bend)/np.deg2rad(18),0,1)
 transition_weight=torch.tensor(context*(.18+.82*small),dtype=dtype)
 swivel_limit=torch.tensor(1.3-1.10*context*small,dtype=dtype)
x=torch.zeros((N,len(selected),3),dtype=dtype,requires_grad=True);movevar=torch.zeros((N,3),dtype=dtype,requires_grad=True);swivel=torch.zeros((N,2),dtype=dtype,requires_grad=True)
limits=torch.tensor([.4 if j==7 else .25 if j in [5,6] else .2 for j in selected],dtype=dtype)[None,:,None]
face_local=torch.tensor(d['face_local'],dtype=dtype);face_uv=torch.tensor(xy[:,[0,31]],dtype=dtype)
native_head=base[:,7];toward=nunit(-native_head[:,:3,3]);visibility=np.clip(((native_head[:,:3,1]*toward).sum(1)+.25)/.45,0,1)
FW=torch.tensor(np.clip((scores[:,[0,31]]-2)/3,0,1)*visibility[:,None],dtype=dtype)
if os.environ.get('MHA_TEST_FACE_VISIBILITY')=='1':
 # An occluded eye is an inferred anatomical point, not an image measurement.
 # Reuse the same geometric visibility already required for nose/chin fitting.
 weights[:,-2:]*=visibility[:,None]
 W=torch.tensor(weights,dtype=dtype)
motion_data=None
temporal_core=None
if os.environ.get('MHA_TEST_TEMPORAL_BODY')=='1':
 core_prior=np.load(f/'temporal_core.npz');temporal_core={j:torch.tensor(core_prior[k],dtype=dtype) for j,k in [(1,'pelvis'),(4,'chest')]}
if os.environ.get('MHA_TEST_IMAGE_MOTION')=='1':
 flow=np.load(f/'image_motion.npz');lookup={int(j):i for i,j in enumerate(flow['ids'])}
 ix=[lookup[j] for j in observations];fi=[lookup[j] for j in [0,31]]
 motion_data=(torch.tensor(flow['delta'][:,ix],dtype=dtype),torch.tensor(flow['weight'][:,ix],dtype=dtype),torch.tensor(flow['delta'][:,fi],dtype=dtype),torch.tensor(flow['weight'][:,fi],dtype=dtype))
def rotations(v):
 a,b,c=v.unbind(-1);z=torch.zeros_like(a);K=torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).reshape(*v.shape[:-1],3,3);theta=v.norm(dim=-1)[...,None,None]
 return identity+torch.sinc(theta/torch.pi)*K+.5*torch.sinc(theta/(2*torch.pi)).square()*(K@K)
def difference(v,order,scale,coefficient):
 return coefficient*(torch.diff(v,n=order,dim=0)/scale).square().mean()*(fps/30)**(2*order) if N>order else v.sum()*0
from reference_pose.condition_pose import coordinates,variables
basis_map=coordinates(N,fps)
conditioned=basis_map is not None
if conditioned:torch.set_num_threads(1 if N<=360 else 2)
def evaluate(safe_reach=False):
 global loss_terms
 delta=limits*torch.tanh(variables(x,basis_map,0));rot=rotations(delta)
 move=.25*torch.tanh(variables(movevar,basis_map,1))
 angle=swivel_limit*torch.tanh(variables(swivel,basis_map,2))
 wr={0:root_basis};wp={0:root_position}
 for j,parent,slot,pose,orient_parent,orient,offset in chain:
  local=pose if slot is None else pose@rot[:,slot]
  wr[j]=wr[parent]@orient_parent@local@orient
  wp[j]=T+move if j==1 else wp[parent]+(wr[parent]@offset).squeeze(-1)
 hips=torch.stack([wp[68],wp[73]],1);direction=A-hips;distance=direction.norm(dim=-1);axis=unit(direction)
 pole=torch.einsum('nij,nsj->nsi',wr[1]@RBASE.transpose(-1,-2),P);pole=unit(pole-axis*(pole*axis).sum(-1,keepdim=True))
 pole=pole*torch.cos(angle)[...,None]+torch.cross(axis,pole,dim=-1)*torch.sin(angle)[...,None]
 along=(L[:,0]**2-L[:,1]**2+distance.square())/(2*distance.clamp_min(1e-8))
 r2=L[:,0]**2-along.square()
 if safe_reach:
  # A trial point at full extension has a singular knee gradient. A C1
  # continuation helps the line search leave it. Rebuild the final pose
  # on the exact reach circle, with the original ankle constraints below.
  threshold=.0002
  height=torch.where(r2>threshold,r2.clamp_min(threshold).sqrt(),
                     np.sqrt(threshold)*torch.exp(.5*(r2.clamp_max(threshold)/threshold-1)))
 else:
  height=r2.clamp_min(1e-10).sqrt()
 knees=hips+axis*along[...,None]+pole*height[...,None]
 for side,(k,a) in enumerate([(69,70),(74,75)]):wp[k]=knees[:,side];wp[a]=A[:,side]
 xyz=torch.stack([wp[j] for j in joints],1);projected=xyz[:,:,:2]/xyz[:,:,2,None]*focal+center
 error=(projected-UV)/6.;image=(W*2*(torch.sqrt(1+error.square().sum(-1))-1)).mean()
 face=wp[7][:,None]+torch.einsum('nij,kj->nki',wr[7],face_local);fp=face[:,:,:2]/face[:,:,2,None]*focal+center
 face_error=((fp-projected[:,-2:].mean(1)[:,None])-(face_uv-UV[:,-2:].mean(1)[:,None]))/4.
 image+=.3*(FW*2*(torch.sqrt(1+face_error.square().sum(-1))-1)).mean()
 fa=fp[:,1]-fp[:,0];oa=face_uv[:,1]-face_uv[:,0];cos=(fa*oa).sum(-1)/(fa.norm(dim=-1)*oa.norm(dim=-1)).clamp_min(1.)
 image+=.6*(FW.min(1).values*(1-cos)/.02).mean()
 if motion_data is not None:
  # Fit measured pixel displacement, including acceleration and sharp moves.
  # This is not a penalty on motion or a temporal averaging operation.
  md,mw,fd,fw=motion_data
  residual=(torch.diff(projected,dim=0)-md)/3.
  image+=.35*(mw*2*(torch.sqrt(1+residual.square().sum(-1))-1)).mean()
  residual=(torch.diff(fp,dim=0)-fd)/3.
  image+=.15*(fw*FW[:-1]*FW[1:]*2*(torch.sqrt(1+residual.square().sum(-1))-1)).mean()
 prior=.07*(delta/.15).square().mean()+.025*(move/.10).square().mean()+.02*(angle/.35).square().mean()
 if transition_weight is not None:
  prior+=.90*(transition_weight*(angle/.22).square()).mean()
  adjacent=torch.maximum(transition_weight[1:],transition_weight[:-1])
  prior+=1.20*(adjacent*(torch.diff(angle,dim=0)/(.14*30/fps)).square()).mean()
 reach=10000*(torch.relu(distance-(L.sum(-1)-.0007))/.002).square().mean()
 reach+=10000*(torch.relu((L[:,0]-L[:,1]).abs()+.001-distance)/.002).square().mean()
 core=torch.stack([wr[j] for j in [1,2,3,4,5,6,7]],1)
 smooth=difference(T+move,3,.003,48.)+difference(core,2,.02,2.)
 # Position jerk alone does not expose rapid axial rotations. The pelvis
 # and head each need a world-orientation term, not one diluted over bones.
 smooth+=difference(wr[7],2,.01,10.)
 for joint,scale,coefficient in [(1,.01,10.),(4,.015,4.)]:
  if temporal_core is None:smooth+=difference(wr[joint],2,scale,coefficient)
  else:
   # The temporal network supplies a nonzero expected turn. Keep the same
   # regularization budget instead of strengthening an acceleration filter.
   relative=temporal_core[joint].transpose(-1,-2)@wr[joint]
   smooth+=difference(wr[joint],2,scale,coefficient*.35)+difference(relative,2,scale,coefficient*.65)
 relative=torch.stack([wp[j]-T-move for j in [4,7,13,41]],1)
 smooth+=difference(relative,3,.002,.6)+difference(knees-hips,3,.002,.1)+difference(knees,3,.003,.1)
 smooth+=difference(angle,2,.04,.1)
 loss_terms=dict(image=12*image,prior=prior,reach=reach,smooth=smooth)
 return 12*image+prior+reach+smooth,rot,move,knees,projected,distance,core,fp
with torch.no_grad():initial=evaluate();before=initial[4].numpy();before_core=initial[6].numpy();initial_loss=float(initial[0])
budget=640 if conditioned else 3500
def make_optimizer():
 return torch.optim.LBFGS([x,movevar,swivel],lr=.7,max_iter=budget,line_search_fn='strong_wolfe',tolerance_change=1e-10,history_size=50)
optimizer=make_optimizer();counter=0;safe_reach=False
def closure():
 global counter
 optimizer.zero_grad();loss,*_=evaluate(safe_reach);loss.backward();counter+=1
 if counter%50==0:print('SUPPORTED POSE',counter,'/',budget,float(loss.detach()),flush=True)
 return loss
optimizer.step(closure)
with torch.no_grad():
 trial=evaluate()
 retry=(not torch.isfinite(trial[0]) or float(trial[0])>initial_loss or
        float((trial[5]-L.sum(-1)).max())>-.0004)
if retry:
 print('SUPPORTED POSE: retry near full extension, ankle targets unchanged',flush=True)
 with torch.no_grad():
  x.zero_();movevar.zero_();swivel.zero_()
 # Do not accept a faster solve at the expense of exact ankle constraints.
 basis_map=None;budget=3500
 optimizer=make_optimizer();safe_reach=True
 optimizer.step(closure)
with torch.no_grad():loss,rot,move,knees,after,distance,core,face=evaluate();rot=rot.numpy();move=move.numpy();knees=knees.numpy();after=after.numpy();core=core.numpy();excess=float((distance-L.sum(-1)).max())
if excess>-.0004:raise ValueError('Insufficient margin at leg extension: %.3f mm (required 0.4 mm)'%(-1000*excess))
if not all(np.isfinite(v).all() for v in [rot,move,knees,after]):raise ValueError('Non-finite supported pose fit')
for j,ix in index.items():q[:,j-1]=q[:,j-1]@rot[:,ix]
t+=move
def frame(direction,hinge):
 u=nunit(direction);v=nunit(hinge-u*np.dot(hinge,u));return np.stack([u,v,np.cross(u,v)],1)
maxerror=0.
for i in range(N):
 for side,(h,k,a,toe) in enumerate([(68,69,70,71),(73,74,75,76)]):
  cw=world_fk(q[i],t[i],d);hp=cw[h,:3,3];kp=knees[i,side];target=targets[i,side]
  oldupper=base[i,k,:3,3]-base[i,h,:3,3];oldlower=base[i,a,:3,3]-base[i,k,:3,3];oldhinge=nunit(np.cross(oldupper,oldlower));hinge=nunit(np.cross(kp-hp,target-kp))
  ur=frame(kp-hp,hinge)@frame(oldupper,oldhinge).T@base[i,h,:3,:3];lr=frame(target-kp,hinge)@frame(oldlower,oldhinge).T@base[i,k,:3,:3]
  set_world(q[i],cw,h,ur,d);cw=world_fk(q[i],t[i],d);set_world(q[i],cw,k,lr,d);cw=world_fk(q[i],t[i],d);set_world(q[i],cw,a,s['foot_rot'][i,side],d);cw=world_fk(q[i],t[i],d);set_world(q[i],cw,toe,s['toe_rot'][i,side],d);cw=world_fk(q[i],t[i],d)
  maxerror=max(maxerror,float(np.linalg.norm(cw[a,:3,3]-target)))
assert maxerror<1e-5
reconstructed=[]
world=np.array([world_fk(pose,location,d) for pose,location in zip(q,t)])
if hidden_by_torso[...,1].any():
 from reference_pose.hidden_arm import guarded_reconstruction
 q,reconstructed=guarded_reconstruction(q,t,d,world,torso_mesh,faces,hidden_by_torso,focal,fps)
 for event in reconstructed:
  event['source_frames']=p['source_frames'][event.pop('first'):event.pop('last')+1].tolist()
from reference_pose.head_profile import estimate as estimate_heading,apply as apply_heading
face_scale=np.linalg.norm(d['face_local'][0]-d['face_local'][1])
_,heading_correction,heading_support=estimate_heading(
 world[:,7],d['transforms'][:,7],obs,focal,face_scale,s['ground_normal'],fps)
q=apply_heading(q,t,d,world,heading_correction,s['ground_normal'])
from reference_pose.head_tilt import apply as apply_tilt, ear_landmarks, estimate as estimate_tilt
profile_evidence=dict(source_frames=[],max_correction_deg=0.)
if (f/'knee_sapiens.npz').is_file():
 from reference_pose.head_profile import estimate_independent
 with np.load(f/'knee_sapiens.npz',allow_pickle=False) as witness:
  if np.array_equal(witness['source_frames'],p['source_frames']):
   latest=np.array([world_fk(pose,location,d) for pose,location in zip(q,t)])
   change,weight=estimate_independent(latest,obs,witness['xyc'],s['ground_normal'],fps)
   q=apply_heading(q,t,d,latest,change,s['ground_normal'])
   profile_evidence=dict(source_frames=p['source_frames'][weight>.8].tolist(),
                         max_correction_deg=float(np.rad2deg(abs(change).max())))
head_tilt=dict(source_frames=[],max_correction_deg=0.)
if (f/'seed_geometry.npz').is_file():
 world=np.array([world_fk(pose,location,d) for pose,location in zip(q,t)])
 with np.load(f/'seed_geometry.npz') as geometry:ears=ear_landmarks(geometry)
 tilt_axis,tilt_correction,tilt_support,tilt_before,tilt_after=estimate_tilt(
     world,d,ears,obs,s['ground_normal'],fps)
 q=apply_tilt(q,t,d,world,tilt_axis,tilt_correction)
 visible=tilt_support>.30
 head_tilt=dict(source_frames=p['source_frames'][visible].tolist(),
                max_correction_deg=float(np.rad2deg(abs(tilt_correction).max())))
 if visible.any():
  head_tilt['profile_angle_error_deg']=[float(np.median(v[visible])) for v in (tilt_before,tilt_after)]
report=dict(preconditioned=bool(conditioned and not retry),fallback=bool(retry),iterations=counter,initial_loss=initial_loss,final_loss=float(loss),loss_terms={k:float(v) for k,v in loss_terms.items()},max_root_change_cm=float(np.linalg.norm(move,axis=-1).max()*100),max_ankle_error_mm=maxerror*1000,contact_targets_unchanged=True)
report['arm_observations_behind_torso']={
 side:{joint:p['source_frames'][hidden_by_torso[:,i,j]].tolist()
       for j,joint in enumerate(('elbow','wrist'))}
 for i,side in enumerate(('left','right'))}
report['reconstructed_arm_intervals']=reconstructed
report['head_profile_two_detectors']=profile_evidence
report['head_heading_profile']=dict(
 source_frames=p['source_frames'][heading_support>.15].tolist(),
 max_correction_deg=float(np.rad2deg(abs(heading_correction).max())))
report['head_tilt_profile']=head_tilt
for label,projection in [('before',before),('after',after)]:
 errors=np.linalg.norm(projection-uv,axis=-1);values={}
 for name,indices in [('knees',[7,10]),('hips',[6,9]),('head',[12,13]),('shoulders',[0,3]),('arms',[1,2,4,5])]:
  valid=weights[:,indices]>.2;measured=errors[:,indices][valid]
  values[name]=dict(median_px=float(np.median(measured)),p95_px=float(np.percentile(measured,95))) if len(measured) else dict(median_px=None,p95_px=None)
 report[label]=values
p['poses']=q;p['translation']=t;p['support_image_refined']=np.array(True);np.savez_compressed(f/'support_parameters.npz',**p)
(f/'supported_pose_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if conditioned:torch.set_num_threads(4)
