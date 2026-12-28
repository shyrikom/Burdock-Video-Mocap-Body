"""Constrained quaternion trajectory fit outside planted intervals only."""
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
data=json.load(open(sys.argv[1],encoding='utf-8'));result={};metrics={}
for name,row in data['curves'].items():
 q=np.asarray(row['quaternions'],float);q/=np.linalg.norm(q,axis=1,keepdims=True);n=len(q)
 for i in range(1,n):
  if np.dot(q[i-1],q[i])<0:q[i]*=-1
 fixed=np.asarray(row['fixed'],bool);free=~fixed
 # The quaternion signs follow time, so a turn through 180 degrees does not
 # introduce a component discontinuity. Planted samples remain bit-identical.
 D=np.diff(np.eye(n),n=3,axis=0);A=np.eye(n)+1.5*(data['fps']/24.)**6*(D.T@D)
 fitted=q.copy()
 if free.any():fitted[free]=np.linalg.solve(A[np.ix_(free,free)],q[free]-A[np.ix_(free,fixed)]@q[fixed])
 lengths=np.linalg.norm(fitted,axis=1,keepdims=True)
 if np.min(lengths)<.5:raise ValueError('Leg rotation fit crossed an ambiguous quaternion interval')
 fitted/=lengths;fitted[fixed]=q[fixed]
 change=np.degrees(2*np.arccos(np.clip(np.abs(np.sum(fitted*q,axis=1)),0,1)))
 result[name]=fitted.tolist();metrics[name]=float(change.max())
json.dump(dict(curves=result,max_change_degrees=metrics),open(sys.argv[2],'w',encoding='utf-8'))
print('TRANSITIONS',max(metrics.values(),default=0.),flush=True)
