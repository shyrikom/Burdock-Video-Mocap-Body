"""Fit a temporally coherent body to independent visible image landmarks.

Rotations and the root are refined; bone lengths and identity stay fixed.
The framewise 3D estimate supplies depth and twist priors.
"""
import os,sys,json
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import numpy as np,torch
from reference_pose.grip import world_fk
torch.set_num_threads(4);dtype=torch.float64
folder=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
d=dict(np.load(folder/'native_cache.npz'));m=json.loads((folder/'manifest.json').read_text());obs=json.loads((folder/'observations.json').read_text())
q=d['poses'].copy();t=d['translation'].copy();N=len(q);fps=m['fps']
selected=[1,2,3,4,5,6,7,12,13,14,40,41,42,68,69,73,74]
joint_ids=[13,14,15,41,42,43,68,69,70,73,74,75,10,11]
obs_ids=[5,7,9,6,8,10,11,13,15,12,14,16,1,2]
uv=np.array([r['xy'] for r in obs])[:,obs_ids];score=np.array([r['scores'] for r in obs])[:,obs_ids]
weights=np.clip((score-1.5)/3.,0,1);weights[:,-2:]*=.6
needed=set(joint_ids+[1,2,3,4,5,6,7]);parents=d['parents']
for j in list(needed):
 while j>0:j=int(parents[j]);needed.add(j)
needed=sorted(needed);index={j:i for i,j in enumerate(selected)}
Q=torch.tensor(q,dtype=dtype);T=torch.tensor(t,dtype=dtype);O=torch.tensor(d['offsets'],dtype=dtype)
OP=torch.tensor(d['orient_parent_t'],dtype=dtype);OR=torch.tensor(d['orient'],dtype=dtype)
UV=torch.tensor(uv,dtype=dtype);W=torch.tensor(weights,dtype=dtype)
focal=m['focal_px'];center=torch.tensor(np.array(m['image_size'])/2,dtype=dtype)
x=torch.zeros((N,len(selected),3),dtype=dtype,requires_grad=True)
translation=torch.zeros((N,3),dtype=dtype,requires_grad=True)
limits=torch.tensor([.5 if j==7 else .25 if j in [1,2,3,4,5,6] else .4 for j in selected],dtype=dtype)[None,:,None]
face_local=torch.tensor(d['face_local'],dtype=dtype)
face_uv=torch.tensor(np.array([r['xy'] for r in obs])[:,[0,31]],dtype=dtype)
eye_uv=UV[:,-2:].mean(1)
face_score=np.clip((np.array([r['scores'] for r in obs])[:,[0,31]]-2)/3,0,1)
native_head=d['transforms'][:,7];forward=native_head[:,:3,1];toward=-native_head[:,:3,3];toward/=np.linalg.norm(toward,axis=1)[:,None]
visibility=np.clip((np.sum(forward*toward,axis=1)+.25)/.45,0,1)
face_weight=torch.tensor(face_score*visibility[:,None],dtype=dtype)
def rotations(v):
 a,b,c=v.unbind(-1);z=torch.zeros_like(a);K=torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).reshape(*v.shape[:-1],3,3)
 theta=torch.linalg.vector_norm(v,dim=-1)[...,None,None]
 return torch.eye(3,dtype=dtype)+torch.sinc(theta/torch.pi)*K+.5*torch.sinc(theta/(2*torch.pi)).square()*(K@K)
def evaluate():
 delta=limits*torch.tanh(x);rot=rotations(delta);move=.08*torch.tanh(translation)
 wr={0:torch.eye(3,dtype=dtype).expand(N,3,3)};wp={0:torch.zeros((N,3),dtype=dtype)}
 for j in needed:
  if j==0:continue
  local=Q[:,j-1]@rot[:,index[j]] if j in index else Q[:,j-1]
  pa=int(parents[j]);wr[j]=wr[pa]@OP[j]@local@OR[j]
  wp[j]=T+move if j==1 else wp[pa]+(wr[pa]@O[j][:,None]).squeeze(-1)
 xyz=torch.stack([wp[j] for j in joint_ids],1);projected=xyz[:,:,:2]/xyz[:,:,2,None]*focal+center
 residual=(projected-UV)/8.;image=(W*(2*(torch.sqrt(1+residual.square().sum(-1))-1))).mean()
 face_xyz=wp[7][:,None]+torch.einsum('nij,kj->nki',wr[7],face_local)
 face_projected=face_xyz[:,:,:2]/face_xyz[:,:,2,None]*focal+center
 # Relative face landmarks constrain pitch without moving the whole torso to
 # compensate for head-shape differences. Hidden faces keep their 3D prior.
 face_error=((face_projected-projected[:,-2:].mean(1)[:,None])-(face_uv-eye_uv[:,None]))/4.
 image+=.15*(face_weight*2*(torch.sqrt(1+face_error.square().sum(-1))-1)).mean()
 face_axis=face_projected[:,1]-face_projected[:,0];observed_axis=face_uv[:,1]-face_uv[:,0]
 cosine=(face_axis*observed_axis).sum(-1)/(face_axis.norm(dim=-1)*observed_axis.norm(dim=-1)).clamp_min(1.)
 image+=.7*(face_weight.min(dim=1).values*(1-cosine)/.02).mean()
 prior=.14*(delta/.15).square().mean()+.15*(move/.04).square().mean()
 core=torch.stack([wr[j] for j in [1,4,7]],1)
 smooth=.6*(torch.diff(core,n=2,dim=0)/.035).square().mean()*(fps/30)**4
 smooth+=.3*(torch.diff(wr[7],n=2,dim=0)/.035).square().mean()*(fps/30)**4
 smooth+=.12*(torch.diff(T+move,n=3,dim=0)/.003).square().mean()*(fps/30)**6
 # Stable world orientations alone can hide opposing neck/spine rotations:
 # the head still jerks in position. Constrain the central chain and its
 # positions relative to the root without filtering away the captured flight.
 central=torch.stack([wr[j] for j in [2,3,5,6,12,40]],1)
 smooth+=.15*(torch.diff(central,n=2,dim=0)/.035).square().mean()*(fps/30)**4
 relative=torch.stack([wp[j]-T-move for j in [4,7,13,41]],1)
 smooth+=.45*(torch.diff(relative,n=3,dim=0)/.002).square().mean()*(fps/30)**6
 limbs=torch.stack([wr[j] for j in [13,14,41,42,68,69,73,74]],1)
 smooth+=.025*(torch.diff(limbs,n=2,dim=0)/.06).square().mean()*(fps/30)**4
 return image+prior+smooth,rot,move,projected,core
with torch.no_grad():_,_,_,before,bcore=evaluate();before=before.numpy();bcore=bcore.numpy()
opt=torch.optim.Adam([x,translation],lr=.025)
for step in range(450):
 opt.zero_grad();loss,*_=evaluate();loss.backward();opt.step()
 if step%100==0:print('BODY IMAGE FIT',step,float(loss.detach()),flush=True)
with torch.no_grad():loss,rot,move,after,acore=evaluate();rot=rot.numpy();t+=move.numpy();after=after.numpy();acore=acore.numpy()
for j,i in index.items():q[:,j-1]=q[:,j-1]@rot[:,i]
d['poses']=q;d['translation']=t;d['transforms']=np.array([world_fk(a,b,d) for a,b in zip(q,t)])
np.savez_compressed(folder/'native_cache.npz',**d)
report={}
for name,p,c in [('before',before,bcore),('after',after,acore)]:
 error=np.linalg.norm(p-uv,axis=-1);report[name]=dict(median_pixel_error=float(np.median(error[weights>.2])),p95_pixel_error=float(np.percentile(error[weights>.2],95)),core_rotation_second_difference_rms=float(np.sqrt(np.mean(np.diff(c,n=2,axis=0)**2))))
report['max_local_correction_deg']=float(np.degrees(np.linalg.norm((limits*torch.tanh(x)).detach().numpy(),axis=-1)).max())
report['bone_lengths_unchanged']=True
report['face_landmarks']={'nose_vertex':4512,'chin_vertex':16,'visible_frames':int(np.sum(visibility>.5)),'relative_to_eyes':True}
(folder/'body_image_fit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
