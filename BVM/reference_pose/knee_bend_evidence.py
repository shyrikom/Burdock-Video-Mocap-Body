"""Correct a transient knee-plane excursion when two image tracks observe its bend."""
import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d
from scipy.optimize import least_squares


def signed_bend(leg):
    upper, lower = leg[..., 1, :] - leg[..., 0, :], leg[..., 2, :] - leg[..., 1, :]
    return np.arctan2(upper[..., 0]*lower[..., 1]-upper[..., 1]*lower[..., 0],
                      np.sum(upper*lower, axis=-1))


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def recover(leg, tracks, visible, fps):
    """Return camera-space knees and swivel angles; tracks have shape (2,N,3,2)."""
    hip, knee, ankle = leg.transpose(1,0,2)
    n = len(knee)
    swivel = np.zeros(n)
    if n < 4:
        return knee.copy(), swivel
    axis = ankle-hip
    axis /= np.maximum(np.linalg.norm(axis,axis=1,keepdims=True), 1e-9)
    pivot = hip + axis*((knee-hip)*axis).sum(1,keepdims=True)
    radial = knee-pivot
    tangent = np.cross(axis,radial)
    def position(turn):
        return pivot+np.cos(turn[:,None])*radial+np.sin(turn[:,None])*tangent
    def projected_angle(turn):
        points = np.stack([hip,position(turn),ankle],axis=1)
        return signed_bend(points[...,:2]/points[...,2:])
    base = projected_angle(swivel)
    raw = signed_bend(tracks)
    agreement = wrap(raw[1]-raw[0])
    observed = wrap(raw[0]+.5*agreement)
    lengths = np.linalg.norm(np.diff(tracks,axis=2),axis=-1)
    reliable = (visible.all(0) & np.isfinite(raw).all(0) & (abs(agreement)<np.deg2rad(8))
                & (lengths.min(axis=(0,2))>12) & (np.linalg.norm(radial,axis=1)>.008))
    observed = np.where(reliable,observed,base)
    error = wrap(base-observed)
    # A brief reversal relative to both tracks distinguishes a false kick
    # from a sustained anatomical offset or a correctly observed fast action.
    step = np.where(reliable[1:] & reliable[:-1],wrap(np.diff(error)),0.)
    radius = max(2, round(.16*fps))
    both_directions = (maximum_filter1d(step,size=2*radius+1,mode='constant') > np.deg2rad(4)*30/fps) & (
        maximum_filter1d(-step,size=2*radius+1,mode='constant') > np.deg2rad(4)*30/fps)
    seeds = np.r_[False,both_directions] & reliable & (abs(error)>np.deg2rad(9))
    active = maximum_filter1d(seeds.astype(float),size=2*radius+1,mode='constant').astype(bool) & reliable
    edges = np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
    for start, end in edges:
        if end-start < max(5,round(.20*fps)):
            continue
        ids = np.arange(start,end)
        taper = np.clip(np.minimum(ids-start,end-1-ids)/max(1,.09*fps),0,1)
        def angles(x):
            turn = np.zeros(n)
            turn[ids] = taper*x
            return projected_angle(turn)[ids]
        eye = sparse.eye(len(ids),format='csr')
        d = eye[1:]-eye[:-1]
        design = sparse.vstack([eye,eye,abs(d),abs(d)],format='csr')
        def residual(x):
            delta = wrap(angles(x)-observed[ids])
            return np.r_[delta/.038,x/.65,wrap(np.diff(delta))/.028,np.diff(x)/.25]
        fit = least_squares(residual,np.zeros(len(ids)),jac_sparsity=design,bounds=(-.72,.72))
        if not fit.success:
            continue
        candidate = angles(fit.x)
        old_step = abs(wrap(np.diff(error[ids])))
        new_step = abs(wrap(np.diff(wrap(candidate-observed[ids]))))
        turn = np.zeros(n)
        turn[ids] = taper*fit.x
        def peak_thigh_speed(k):
            v = k[ids]-hip[ids]
            v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
            return np.arccos(np.clip((v[1:]*v[:-1]).sum(1),-1,1)).max()
        if (new_step.max() < .8*old_step.max()
                and np.mean(abs(wrap(candidate-observed[ids]))) < .8*np.mean(abs(error[ids]))
                and peak_thigh_speed(position(turn)) <= peak_thigh_speed(knee)):
            swivel[ids] = turn[ids]
    return np.where(swivel[:,None]!=0,position(swivel),knee), swivel
