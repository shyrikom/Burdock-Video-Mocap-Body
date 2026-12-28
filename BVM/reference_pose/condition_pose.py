"""Full-rank coordinates for LBFGS on the coupled, supported pose problem.

The energy contains velocity, curvature and jerk terms at different
physical scales. With a raw frame basis the line search is limited by a
one-frame impulse even when the remaining error spans a complete stride.
Only change the optimization coordinates. No frame or frequency is removed,
no observation is averaged and no contact or loss weight is changed.
"""
import math


def coordinates(count,fps):
    if not (32 <= count <= 768 and math.isfinite(fps) and 12. <= fps <= 120.):
        return None
    import torch
    import numpy as np
    from scipy.linalg import solve_triangular
    eye=np.eye(count)
    maps=[]
    for order,penalty,gain in ((2,250.,1.),(3,700.,.12),(2,3.,.5)):
        diff=np.diff(eye,axis=0,n=order)
        normal=eye+penalty*(fps/60.)**(2*order)*(diff.T@diff)
        factor=np.linalg.cholesky(normal)
        transform=solve_triangular(factor.T,eye,lower=False)
        maps.append(torch.as_tensor(gain*transform))
    return maps


def variables(x,maps,slot):
    if maps is None:return x
    return (maps[slot]@x.reshape(x.shape[0],-1)).reshape_as(x)
