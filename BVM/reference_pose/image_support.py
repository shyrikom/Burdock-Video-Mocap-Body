"""One sequence solve for image fidelity, smooth root motion and leg reach."""
import numpy as np,torch
from reference_pose.automatic_support import SupportFitRejected

@torch.inference_mode(False)
@torch.enable_grad()
def fit_root(world,targets,contact,data,manifest):
 torch.set_num_threads(4);dtype=torch.float64;fps=manifest['fps'];N=len(world)
 if N<1 or np.shape(targets)!=(N,2,3) or np.shape(contact)!=(N,2):
  raise ValueError('Expected one pair of ankle targets and weights per frame')
 hips=world[:,:,:3,3][:,[68,73]];ankles=world[:,:,:3,3][:,[70,75]]
 lengths=np.array([np.linalg.norm(data['offsets'][k])+np.linalg.norm(data['offsets'][a]) for k,a in [(69,70),(74,75)]])
 safe_lengths=lengths-.002
 centers=targets-hips
 gap=np.linalg.norm(centers[:,0]-centers[:,1],axis=1)-safe_lengths.sum()
 # Each ankle restricts the pelvis to a ball. Two disjoint balls cannot be
 # reconciled by the sequence optimizer at its 0.3 mm per-leg tolerance.
 conflict=np.flatnonzero((gap>.0006)&(np.asarray(contact)>=1).all(axis=1))
 if len(conflict):
  frames=np.asarray(data.get('source_frames',np.arange(N)))[conflict]
  raise SupportFitRejected('incompatible_ankle_targets','Ankle targets admit no common pelvis position.',
                           source_frames=frames.tolist(),max_gap_mm=float(gap[conflict].max()*1000))
 H=torch.tensor(hips,dtype=dtype);A=torch.tensor(targets,dtype=dtype);W=torch.tensor(contact,dtype=dtype)
 D=torch.tensor(np.minimum(np.linalg.norm(ankles-hips,axis=-1),lengths-.0004),dtype=dtype)
 torso=torch.tensor(world[:,:,:3,3][:,[1,4,7,13,41]],dtype=dtype)
 uv=torso[:,:,:2]/torso[:,:,2,None];focal=manifest['focal_px']
 initial=np.median(targets-ankles,axis=1)
 x=torch.tensor(initial,dtype=dtype,requires_grad=True)
 native_root=torch.tensor(data['translation'],dtype=dtype)
 safe=torch.tensor(safe_lengths,dtype=dtype)
 def evaluate():
  delta=x;distance=(A-H-delta[:,None]).norm(dim=-1)
  xyz=torso+delta[:,None];image=(xyz[:,:,:2]/xyz[:,:,2,None]-uv)*focal
  fit=(W*((distance-D)/.018).square()).mean()
  reach=10000*(W*(torch.relu(distance-safe)/.002).square()).mean()
  prior=.06*(delta/.10).square().mean()+2*(image/5.).square().mean()
  # A ballistic arc has zero third difference. Penalize the actual resulting
  # trajectory, not only an added correction on top of a jagged baseline.
  temporal=delta.sum()*0
  if N>2:temporal+=.5*(torch.diff(delta,n=2,dim=0)/.008).square().mean()*(fps/30)**4
  if N>3:temporal+=48*(torch.diff(native_root+delta,n=3,dim=0)/.003).square().mean()*(fps/30)**6
  # Avoid introducing visible acceleration that is absent from the image.
  if N>2:temporal+=.5*(torch.diff(image,n=2,dim=0)/1.5).square().mean()*(fps/30)**4
  return fit+reach+prior+temporal,delta,image,distance
 opt=torch.optim.LBFGS([x],max_iter=1100,lr=.8,line_search_fn='strong_wolfe',tolerance_change=1e-11)
 def closure():
  opt.zero_grad();loss,*_=evaluate();loss.backward();return loss
 opt.step(closure)
 with torch.no_grad():
  loss,delta,image,distance=evaluate();excess=float(((distance-safe)*W).max());delta=delta.numpy();error=image.norm(dim=-1).numpy()
 if excess>.0003:
  raise SupportFitRejected('support_reach_not_converged','Sequence reach solve did not converge.',max_excess_mm=excess*1000)
 if np.linalg.norm(delta,axis=-1).max()>1.5*lengths.min():
  raise SupportFitRejected('implausible_floor_displacement','Floor calibration requires an implausible body displacement.')
 jerk=np.diff(data['translation']+delta,n=3,axis=0) if N>3 else np.zeros((1,3))
 return delta,dict(max_shift_cm=float(np.linalg.norm(delta,axis=-1).max()*100),median_torso_projection_change_px=float(np.median(error)),max_torso_projection_change_px=float(error.max()),max_reach_excess_mm=excess*1000,root_jerk_rms_cm=float(np.sqrt(np.mean(np.sum(jerk*jerk,axis=1)))*100),root_jerk_max_cm=float(np.linalg.norm(jerk,axis=1).max()*100),per_frame_pelvis_projection=False)
