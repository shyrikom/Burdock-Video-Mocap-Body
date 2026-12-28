"""Minimal smooth vertical clearance with one height per planted interval."""
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import diags
data=json.load(open(sys.argv[1],encoding='utf-8'));need=np.asarray(data['need'],float);n,k=need.shape;scale=float(data['scale']);need=need/scale;fps=data['fps'];result=np.zeros_like(need)
for side in range(k):
 groups=np.arange(n)
 for event in data['events']:
  if event['side']==side:groups[event['start']:event['end']+1]=event['start']
 _,groups=np.unique(groups,return_inverse=True);count=groups.max()+1;lower=np.zeros(count)
 np.maximum.at(lower,groups,need[:,side]);lower=np.maximum(lower,0.)
 if lower.max()>.12:raise ValueError('Sole clearance exceeds 12 percent of leg length')
 D2=diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csr')
 D3=diags([-np.ones(n-3),3*np.ones(n-3),-3*np.ones(n-3),np.ones(n-3)],[0,1,2,3],shape=(n-3,n),format='csr')
 w2=.04/.002**2*(fps/24)**4;w3=1./.001**2*(fps/24)**6
 def evaluate(u):
  x=u[groups];a=D2@x;j=D3@x;loss=np.dot(x,x)/.03**2+w2*np.dot(a,a)+w3*np.dot(j,j);g=2*x/.03**2+2*w2*(D2.T@a)+2*w3*(D3.T@j)
  return loss,np.bincount(groups,weights=g,minlength=count)
 fit=minimize(evaluate,lower,jac=True,method='L-BFGS-B',bounds=list(zip(lower,np.maximum(lower,.12))),options=dict(maxiter=1800,ftol=1e-12,gtol=1e-7,maxls=40))
 if not np.isfinite(fit.x).all():raise ValueError('Non-finite sole trajectory')
 result[:,side]=fit.x[groups]*scale
assert np.min(result-need*scale)>-1e-7
json.dump(dict(lifts=result.tolist(),max_lift=float(result.max())),open(sys.argv[2],'w',encoding='utf-8'))
