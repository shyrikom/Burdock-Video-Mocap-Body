"""Observation-driven upper-body correction with an immutable pelvis and legs.

Only new corrections are regularized. The captured motion itself is not
low-pass filtered. Pixel displacement targets retain intentional fast motion.
"""
import os,sys,json
from pathlib import Path
import numpy as np,torch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from reference_pose.grip import world_fk
torch.set_num_threads(4);dtype=torch.float64
f=Path(os.environ['MHA_JOB_DIR'])/'demo/body';d=dict(np.load(f/'native_cache.npz'));p=dict(np.load(f/'final_parameters.npz'));m=json.loads((f/'manifest.json').read_text());obs=json.loads((f/'observations.json').read_text())
q=p['poses'].copy();t=p['translation'].copy();N=len(q);fps=m['fps'];base=np.array([world_fk(a,b,d) for a,b in zip(q,t)])
selected=[2,3,4,5,6,7,12,13,14,40,41,42];joints=[13,14,15,41,42,43,10,11];oid=[5,7,9,6,8,10,1,2]
parents=d['parents'];needed=set(joints+selected)
for j in list(needed):
 while j>0:j=int(parents[j]);needed.add(j)
needed=sorted(needed);index={j:i for i,j in enumerate(selected)}
xy=np.array([r['xy'] for r in obs]);score=np.array([r['scores'] for r in obs]);uv=xy[:,oid]
head=base[:,7];toward=-head[:,:3,3];toward/=np.linalg.norm(toward,axis=1,keepdims=True);visibility=np.clip(((head[:,:3,1]*toward).sum(1)+.25)/.45,0,1)
weights=np.clip((score[:,oid]-1.5)/3,0,1);weights[:,-2:]*=visibility[:,None]
if os.environ.get('MHA_TEST_VISIBILITY_V2')=='1':
 from reference_pose.observation_visibility import upper_body
 visible=upper_body(base);visibility=visible['face'];weights=np.clip((score[:,oid]-1.5)/3,0,1);weights[:,-2:]*=visible['eyes'];weights[:,[0,3]]*=visible['shoulders']
if os.environ.get('MHA_TEST_FACE_CONSISTENCY')=='1':
 from reference_pose.observation_visibility import face_landmark_consistency
 face_quality=face_landmark_consistency(xy);visibility*=face_quality;weights[:,-2:]*=face_quality[:,None]
Q=torch.tensor(q,dtype=dtype);T=torch.tensor(t,dtype=dtype);O=torch.tensor(d['offsets'],dtype=dtype);OP=torch.tensor(d['orient_parent_t'],dtype=dtype);OR=torch.tensor(d['orient'],dtype=dtype)
UV=torch.tensor(uv,dtype=dtype);W=torch.tensor(weights,dtype=dtype);center=torch.tensor(np.array(m['image_size'])/2,dtype=dtype);focal=m['focal_px']
FL=torch.tensor(d['face_local'],dtype=dtype);FUV=torch.tensor(xy[:,[0,31]],dtype=dtype);FW=torch.tensor(np.clip((score[:,[0,31]]-2)/3,0,1)*visibility[:,None],dtype=dtype)
flow=np.load(f/'image_motion.npz');lookup={int(j):i for i,j in enumerate(flow['ids'])};ix=[lookup[j] for j in oid];fi=[lookup[j] for j in [0,31]]
MD=torch.tensor(flow['delta'][:,ix],dtype=dtype);MW=torch.tensor(flow['weight'][:,ix],dtype=dtype);FD=torch.tensor(flow['delta'][:,fi],dtype=dtype);FM=torch.tensor(flow['weight'][:,fi],dtype=dtype)
limits=torch.tensor([.4 if j==7 else .25 if j in [5,6] else .18 for j in selected],dtype=dtype)[None,:,None];x=torch.zeros((N,len(selected),3),dtype=dtype,requires_grad=True)
coupled=os.environ.get('MHA_TEST_COHERENT_CHAIN')=='1'
groups={2:(0,.25),3:(0,.35),4:(0,.4),5:(1,.5),6:(1,.5),7:(2,1),12:(3,1),13:(4,1),14:(5,1),40:(6,1),41:(7,1),42:(8,1)}
depth_prior=os.environ.get('MHA_TEST_IMAGE_DEPTH_PRIOR')=='1';depth_ids=[4,5,6,7,13,41];depth_reference=torch.tensor(base[:,:,:3,3][:,depth_ids,2],dtype=dtype)
if coupled:
 limits=torch.tensor([.45,.35,.4,.18,.18,.18,.18,.18,.18],dtype=dtype)[None,:,None];x=torch.zeros((N,9,3),dtype=dtype,requires_grad=True)
carry=os.environ.get('MHA_TEST_OCCLUSION_CARRY')=='1';prior_weight=torch.ones_like(x)
if carry:
 observed=torch.maximum(W[:,-2:].max(1).values,FW.max(1).values)
 for group in ([1,2] if coupled else [index[5],index[6],index[7]]):prior_weight[:,group,:]=(.05+.95*observed)[:,None]
def rotations(v):
 a,b,c=v.unbind(-1);z=torch.zeros_like(a);K=torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).reshape(*v.shape[:-1],3,3);theta=v.norm(dim=-1)[...,None,None]
 return torch.eye(3,dtype=dtype)+torch.sinc(theta/torch.pi)*K+.5*torch.sinc(theta/(2*torch.pi)).square()*(K@K)
def robust(e,w):return (w*2*(torch.sqrt(1+e.square().sum(-1))-1)).mean()
def evaluate():
 delta=limits*torch.tanh(x);rot=rotations(delta);wr={0:torch.eye(3,dtype=dtype).expand(N,3,3)};wp={0:torch.zeros((N,3),dtype=dtype)};effective={}
 for j in needed:
  if j==0:continue
  pa=int(parents[j]);local=Q[:,j-1]
  if j in index:
   if coupled:
    group,fraction=groups[j];pre=wr[pa]@OP[j]@local
    change=pre.transpose(-1,-2)@rotations(delta[:,group]*fraction)@pre
   else:change=rot[:,index[j]]
   effective[j]=change;local=local@change
  wr[j]=wr[pa]@OP[j]@local@OR[j];wp[j]=T if j==1 else wp[pa]+(wr[pa]@O[j][:,None]).squeeze(-1)
 xyz=torch.stack([wp[j] for j in joints],1);projected=xyz[:,:,:2]/xyz[:,:,2,None]*focal+center
 face=wp[7][:,None]+torch.einsum('nij,kj->nki',wr[7],FL);fp=face[:,:,:2]/face[:,:,2,None]*focal+center
 loss=robust((projected-UV)/6,W)
 face_error=((fp-projected[:,-2:].mean(1)[:,None])-(FUV-UV[:,-2:].mean(1)[:,None]))/4
 loss+=.3*robust(face_error,FW)
 fa=fp[:,1]-fp[:,0];oa=FUV[:,1]-FUV[:,0];cos=(fa*oa).sum(-1)/(fa.norm(dim=-1)*oa.norm(dim=-1)).clamp_min(1.)
 loss+=.6*(FW.min(1).values*(1-cos)/.02).mean()
 loss+=.35*robust((torch.diff(projected,dim=0)-MD)/3,MW*W[:-1]*W[1:])
 loss+=.15*robust((torch.diff(fp,dim=0)-FD)/3,FM*FW[:-1]*FW[1:])
 if depth_prior:
  # 2D correspondence supplies no independent metric depth observation.
  # Retain the reconstruction's moving depth trajectory instead of letting
  # projected landmark errors invent per-frame forward/backward neck motion.
  depth=torch.stack([wp[j][:,2] for j in depth_ids],1)
  loss+=5*((depth-depth_reference)/.01).square().mean()
 # Stay with the existing pose when image evidence is absent. Regularize
 # only correction changes, not the original movement or its acceleration.
 loss+=.12*(prior_weight*(delta/.12).square()).mean()
 loss+=.12*(torch.diff(delta,n=2,dim=0)/.025).square().mean()*(fps/30)**4
 return loss,torch.stack([effective[j] for j in selected],1),projected,fp
with torch.no_grad():initial=float(evaluate()[0])
optimizer=torch.optim.LBFGS([x],lr=.7,max_iter=1800,line_search_fn='strong_wolfe',tolerance_change=1e-10,history_size=40);counter=0
def closure():
 global counter
 optimizer.zero_grad();loss,*_=evaluate();loss.backward();counter+=1
 if counter%100==0:print('UPPER OBSERVATIONS',counter,float(loss.detach()),flush=True)
 return loss
optimizer.step(closure)
with torch.no_grad():loss,rot,projection,fp=evaluate();rot=rot.numpy()
for j,ix in index.items():q[:,j-1]=q[:,j-1]@rot[:,ix]
world=np.array([world_fk(a,b,d) for a,b in zip(q,t)]);fixed=[1,68,69,70,71,73,74,75,76];error=float(np.abs(world[:,fixed]-base[:,fixed]).max());assert error<1e-10
p['poses']=q;p['translation']=t;np.savez_compressed(f/'support_parameters.npz',**p)
report=dict(iterations=counter,initial_loss=initial,final_loss=float(loss),fixed_pelvis_legs_max_matrix_error=error,filtering_original_motion=False,frame_specific_edits=False,coherent_chain_corrections=coupled,image_depth_prior=depth_prior,occlusion_carry=carry)
(f/'upper_observation_report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
