"""Smooth knee flexion without removing the observed compression extrema."""
import numpy as np
from scipy.optimize import lsq_linear

def smooth_bend(angles,fps,max_deviation_degrees=3.,penalty=1.2):
    values=np.asarray(angles,float)
    if not np.isfinite(values).all():raise ValueError('Non-finite knee angle')
    if len(values)<4:return values.copy()
    D=np.diff(np.eye(len(values)),n=3,axis=0)
    A=np.vstack([np.eye(len(values)),np.sqrt(penalty)*(fps/25.)**3*D])
    tolerance=np.deg2rad(max_deviation_degrees);out=[]
    for column in values.T:
        b=np.r_[column,np.zeros(len(D))]
        solved=lsq_linear(A,b,bounds=(column-tolerance,column+tolerance),tol=1e-10,max_iter=200)
        if not solved.success:raise ValueError('Bounded knee smoothing did not converge')
        out.append(solved.x)
    return np.stack(out,axis=1)
