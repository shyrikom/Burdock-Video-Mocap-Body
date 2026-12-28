"""Sequence-wide 3D pelvis fit; runs in the existing external inference env."""
import os,sys,json
os.environ.update(OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
data=json.load(open(sys.argv[1],encoding='utf-8'))
if all(data.get(k) for k in ('allow_first_shift','fixed_foot_targets','sole_mode')):
 try:
  from sole_fit import fit
  result=fit(data)
 except (ImportError,ValueError,ArithmeticError) as exc:
  print('Fallback contact solve:',exc,flush=True)
 else:
  with open(sys.argv[2],'w',encoding='utf-8') as output:
   json.dump(result,output,allow_nan=False)
  print('POSTURE',result['max_shift'],result['reach_excess'],result['evaluations'],flush=True)
  raise SystemExit(0)
import numpy as np,torch
torch.set_num_threads(3)
dtype=torch.float64
lengths=np.asarray(data['lengths']);scale=float(np.median(lengths.sum(-1)));lengths=torch.tensor(lengths/scale,dtype=dtype)
base=torch.tensor(np.asarray(data['relative'])/scale,dtype=dtype);w=torch.tensor(data['weights'],dtype=dtype);anchors=torch.tensor(data['anchors'],dtype=torch.long);angle=torch.tensor(data['angles'],dtype=dtype)
N=len(base);a,b=lengths[:,:,0],lengths[:,:,1];desired=torch.sqrt(a*a+b*b+2*a*b*torch.cos(angle));minimum=torch.minimum(angle,torch.full_like(angle,np.deg2rad(3)));safe=torch.sqrt(a*a+b*b+2*a*b*torch.cos(minimum));sigma=.00025+.002*torch.sin(angle)
if data.get('sole_mode'):sigma=.0015+.004*torch.sin(angle)
trajectory=torch.tensor(np.asarray(data['trajectory'])/scale,dtype=dtype)
fixed_first=not data.get('allow_first_shift',False)
x=torch.zeros((N-1 if fixed_first else N,3),dtype=dtype,requires_grad=True);fps=data['fps'];evaluations=0
bound=torch.tensor([.025,.10,.025] if data.get('sole_mode') else [.1,.1,.1],dtype=dtype)
def evaluate(penalty):
 global evaluations
 delta=torch.cat([torch.zeros((1,3),dtype=dtype),bound*torch.tanh(x)],0) if fixed_first else bound*torch.tanh(x)
 rel=base-w[:,:,None]*delta[:,None] if data.get('fixed_foot_targets',False) else base-w[:,:,None]*(delta[:,None]-delta[anchors]);distance=rel.norm(dim=-1)
 fidelity=.4*(delta/.025).square().mean();fit=(w*((distance-desired)/sigma).square()).mean()
 temporal=1.0*(torch.diff(delta,n=2,dim=0)/.0015).square().mean()*(fps/24)**4 if N>2 else 0.
 if N>3:temporal+=2.*(torch.diff(delta,n=3,dim=0)/.0015).square().mean()*(fps/24)**6
 # Regularize the correction above, not the captured motion itself. Penalizing
 # the path's third differences flattens real takeoffs and landing impulses.
 cosine=((distance.square()-a*a-b*b)/(2*a*b)).clamp(-.9999999,.9999999);bend=torch.acos(cosine)
 continuity=(3. if data.get('sole_mode') else .3)*(torch.diff(bend,n=2,dim=0)/np.deg2rad(3)).square().mean()*(fps/24)**4 if N>2 else 0.
 reach=(w*(torch.nn.functional.softplus((distance-safe)/.0001)*.0001/.00015).square()).mean()
 loss=fit+fidelity+temporal+continuity+penalty*reach
 evaluations+=1
 return loss,delta,distance
for penalty in (30.,300.):
 opt=torch.optim.LBFGS([x],lr=.65,max_iter=450,line_search_fn='strong_wolfe',tolerance_grad=1e-8,tolerance_change=1e-11)
 def closure():
  opt.zero_grad();loss,_,_=evaluate(penalty);loss.backward();return loss
 opt.step(closure)
 with torch.no_grad():loss,delta,distance=evaluate(penalty);excess=float(((distance-safe)*(w>0)).max())
 if excess<1e-6:break
with torch.no_grad():
 loss,delta,distance=evaluate(penalty);out=dict(offsets=(delta.numpy()*scale).tolist(),reach_excess=float(((distance-(a+b))*(w>0)).max()*scale),evaluations=evaluations,loss=float(loss),max_shift=float(delta.norm(dim=-1).max()*scale),scale=scale)
 paths={'before':trajectory.numpy()*scale,'after':(trajectory+delta).numpy()*scale}
 out['trajectory_metrics']={key:{'acceleration_rms_per_frame2':float(np.sqrt(np.mean(np.sum(np.diff(p,n=2,axis=0)**2,axis=-1)))) if N>2 else 0.,'jerk_rms_per_frame3':float(np.sqrt(np.mean(np.sum(np.diff(p,n=3,axis=0)**2,axis=-1)))) if N>3 else 0.} for key,p in paths.items()}
if out['reach_excess']>scale*1e-5:raise ValueError('Planted contacts cannot be reached with a smooth bounded pelvis trajectory: '+str(out['reach_excess']))
with open(sys.argv[2],'w',encoding='utf-8') as f:json.dump(out,f)
print('POSTURE',out['max_shift'],out['reach_excess'],evaluations,flush=True)
