"""Offline translation solve against independent image evidence and jerk.

No ballistic assumption is imposed on feet or the pelvis of a tumbling body.
Coordinates remain camera-relative until a camera/ground solve exists.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def bridge_unobserved_depth(torso, pixels, scores, translation, focal, center, fps):
    """Replace a bounded depth excursion when visible torso scale contradicts it."""
    # The four landmarks are left/right shoulders and left/right hips.
    torso_delta = torso[:, :2] - torso[:, 2:]
    pixel_delta = pixels[:, :2] - pixels[:, 2:]
    ray = ((pixels[:, :2] + pixels[:, 2:]) / 2 - center) / focal
    span = np.linalg.norm(torso_delta[..., :2] - ray * torso_delta[..., 2:], axis=-1)
    pixel_span = np.linalg.norm(pixel_delta, axis=-1)
    implied = focal * span / np.maximum(pixel_span, 1.)
    depth = translation[:, 2]
    scale_agrees = np.max(np.abs(implied / np.maximum(depth[:, None], .1) - 1.), axis=1) < .24
    anchors = (np.min(scores, axis=1) >= 2.8) & (np.min(pixel_span, axis=1) >= 14.) & scale_agrees
    result = translation.copy()
    strength = np.zeros(len(depth))
    indices = np.flatnonzero(anchors)
    for start, end in zip(indices[:-1], indices[1:]):
        count = end - start - 1
        if count < 2 or count > round(.90 * fps) or min(depth[start], depth[end]) <= .1:
            continue
        if max(depth[start], depth[end]) > 1.20 * min(depth[start], depth[end]):
            continue
        window = slice(start + 1, end)
        predicted = np.linspace(depth[start], depth[end], count + 2)[1:-1]
        ratio = depth[window] / predicted
        if np.count_nonzero(ratio > 1.40) < 2:
            continue
        # Only adjust depths that moved away from the camera during the gap.
        # Give measured departure and return frames full weight.
        blend = np.clip((ratio - 1.12) / .22, 0., 1.)
        new_depth = depth[window] + blend * (predicted - depth[window])
        scale = np.divide(new_depth, depth[window], out=np.ones(count), where=depth[window] > .1)
        result[window] *= scale[:, None]
        strength[window] = blend
    return result, strength


def fit_translation(joints_local, uv, confidence, initial, focal, center, fps, depth_strength=None):
    joints_local=np.asarray(joints_local,float)
    uv=np.asarray(uv,float);confidence=np.asarray(confidence,float)
    initial=np.asarray(initial,float);n,m=uv.shape[:2]
    if joints_local.shape!=(n,m,3) or initial.shape!=(n,3):raise ValueError('Shape mismatch')
    valid=np.isfinite(uv).all(-1)&np.isfinite(confidence)&(confidence>0)
    if not np.isfinite(initial).all() or not np.isfinite(joints_local).all():raise ValueError('Nonfinite geometry')
    uv=np.where(valid[...,None],uv,0);weight=np.sqrt(np.where(valid,np.clip(confidence,0,1),0))
    # A third difference vanishes for constant-acceleration motion. Sampling
    # rate scaling makes the physical time scale consistent across videos.
    jerk_scale=.012*(25./fps)**3
    prior_scale = np.broadcast_to([.12, .12, .20], (n, 3)).copy()
    if depth_strength is not None:
        prior_scale[:, 2] = .20 / (1. + 4. * np.asarray(depth_strength))
    def residual(flat):
        t=flat.reshape(n,3);j=joints_local+t[:,None]
        projected=j[:,:,:2]/np.maximum(j[:,:,2:],.1)*focal+center
        error=(projected-uv)/8.
        # Smooth robust image penalty: outliers cannot translate the full body.
        robust=error/np.sqrt(1+(error/3.)**2)
        return np.r_[(robust*weight[...,None]).ravel(),((t-initial)/prior_scale).ravel(),(np.diff(t,n=3,axis=0)/jerk_scale).ravel()]
    rows=n*m*2+n*3+max(n-3,0)*3;sparse=lil_matrix((rows,n*3),dtype=int)
    for i in range(n):
        sparse[i*m*2:(i+1)*m*2,i*3:(i+1)*3]=1
        sparse[n*m*2+i*3:n*m*2+(i+1)*3,i*3:(i+1)*3]=1
    for i in range(n-3):sparse[n*m*2+n*3+i*3:n*m*2+n*3+(i+1)*3,i*3:(i+4)*3]=1
    result=least_squares(residual,initial.ravel(),jac_sparsity=sparse.tocsr(),max_nfev=100,ftol=1e-7,xtol=1e-7,gtol=1e-6)
    return result.x.reshape(n,3),dict(success=bool(result.success),evaluations=result.nfev,cost=float(result.cost),jerk_scale_m=jerk_scale)
