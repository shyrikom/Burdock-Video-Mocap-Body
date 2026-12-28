"""Resolve an ambiguous terminal lunge from both legs and a stationary back toe.

At a cut there is no observation on the far side of a low knee. A polynomial
depth prediction can continue backwards through the planted leg. Only solve
this particular ambiguity when the original surface already crossed the floor.
"""
import numpy as np
from scipy.optimize import least_squares
from .limb_depth import project
from .landing_observations import length


def _solve(x, up, level, uv, side, focal, center, fps, gaps):
    # Solve the two-leg geometry as one system over this short double stance.
    hip = x[:,[68,73]]
    ankle = x[:,[70,75]]
    knee = x[:,[69,74]]
    torso = x[:,[68,73,13,41]]
    reference = project(torso,focal,center)
    depth = x[:,1,2]
    scale = depth/focal
    r = x[:,1]
    rate = fps/30.
    top,bot = length(hip-knee),length(knee-ankle)
    axis = ankle-hip
    if np.min(length(axis))<.065:
        return None
    axis /= length(axis)[...,None]
    base = knee-hip
    radial = base-axis*(base*axis).sum(-1,keepdims=True)
    if np.min(length(radial))<.02:
        return None
    radial /= length(radial)[...,None]
    normal = np.cross(radial,axis)
    other = 1-side
    steady = knee[:,side]@up-level<.075
    steady = steady[:-1] & steady[1:] & (length(np.diff(uv[:,side],axis=0))*scale[1:]*rate<.039)
    if not steady.any():
        return None

    # Three shared translations and a swivel per leg. Hold both lead-in
    # samples fixed. Each lower leg stays attached to its own solved ankle.
    def geometry(params):
        v = np.vstack((np.zeros((2,5)),params.reshape(-1,5)))
        h = hip + v[:,None,:3]
        ray = ankle-h
        dist = length(ray)
        d = ray / np.maximum(.01,dist[...,None])
        offset = (dist**2+top**2-bot**2)/(2.*np.maximum(.01,dist))
        radius = np.sqrt(np.maximum(1.e-9,top**2-offset**2))
        b = np.cross(d,normal)
        b /= np.maximum(.001,length(b)[...,None])
        roll = v[:,3:,None]
        unit = np.cos(roll)*b+np.sin(roll)*np.cross(d,b)
        k = h + d*offset[...,None]+radius[...,None]*unit
        return v,k,dist,np.cross(unit,d)

    def objective(params):
        v,k,dist,p = geometry(params)
        move = v[:,:3]
        height = k@up-level
        screen = (project(k,focal,center)-uv)*scale[:,None,None]
        body = (project(torso+move[:,None],focal,center)-reference)*scale[:,None,None]
        pressure = np.where(gaps<.012, height[:,side]-(knee[:,side]@up-level-gaps+.003), 0.)
        terms = [pressure/.0007, np.diff(k[:,side],axis=0)[steady]*rate/[.018,.032,.0032],
                 screen/.011,body/.014,body.mean(1)/.003,
                 np.diff(body.mean(1),axis=0)*rate/.003,
                 np.diff(body.mean(1),axis=0,n=2)*rate**2/.0028,
                 v[:,:3]/[.075,.075,.285],np.diff(move,axis=0)*rate/[.012,.012,.095],
                 np.diff(move,n=2,axis=0)*rate**2/[.003,.003,.009],v[:,3:]/.95,
                 np.maximum(dist-top-bot+.002,0.)/.0005,
                 np.minimum(height[:,side]-.027,0.)/.0015,
                 np.minimum(height[:,other]-.052,0.)/.002,
                 np.diff(r[:,2]+move[:,2])*rate/.026,
                 np.diff(r+move,n=2,axis=0)*rate**2/[.03,.03,.012],
                 np.diff(r+move,n=3,axis=0)*rate**3/[.006,.006,.004],
                 np.diff(k,n=2,axis=0)*rate**2/[.016,.024,.016],
                 np.diff(k,n=3,axis=0)*rate**3/.01,
                 np.diff(p,axis=0)*rate/.16,
                 np.diff(p,n=2,axis=0)*rate**2/.09,
                 np.diff(v[:,3:],axis=0)*rate/.75]
        return np.concatenate([a.ravel() for a in terms])

    dz = depth[1]-depth[2:]
    first = np.zeros((len(dz),5))
    first[:,:3] = r[2:]/depth[2:,None]*dz[:,None]
    fitted = least_squares(objective,first.ravel(),ftol=2.e-6,xtol=2.e-6,max_nfev=22)
    v,k,dist,p = geometry(fitted.x)
    if (not fitted.success or not np.isfinite(v).all() or not np.isfinite(k).all()
            or (dist>top+bot-.0005).any() or (dist<np.abs(top-bot)+.0005).any()
            or np.max(np.abs(v[:,3:]))>1.25 or np.max(length(v[:,:3]))>.52
            or np.max(np.abs(length(k-(hip+v[:,None,:3]))-top))>1.e-5
            or np.max(np.abs(length(k-ankle)-bot))>1.e-5):
        return None
    if np.ptp(k[2:,side,2])>.60*np.ptp(knee[2:,side,2]):
        return None
    return v[:,:3], k


def at_cut(x,xy,scores,alt,up,level,gaps,state,blocked,focal,center,fps):
    shift = np.zeros_like(x[:,1])
    target = np.zeros_like(x[:,[69,74]])
    used = np.zeros(len(x),bool)
    if (xy is None or alt is None or scores is None or len(x)<12 or up[1]>-.8
            or not 12<=fps<=125 or focal<=0):
        return shift,target,used
    for order in (np.arange(len(x)),np.arange(len(x))[::-1]):
        for side in (0,1):
            k = 69+5*side
            both = (state[order,side]==1)&(state[order,1-side]==3)
            if not both[-1]:
                continue
            free = np.flatnonzero(~both)
            if not len(free):
                continue
            a = int(free[-1]+1)
            count = len(x)-a
            if a<2 or count<max(5,.18*fps) or count>.48*fps:
                continue
            idx = order[a-2:]
            gap = gaps[idx,side]
            q = x[idx]
            if (blocked[idx].any() or used[idx].any() or gap[-1]>-.014 or gap[2]<.02
                    or np.sum(gap[2:]<.012)<max(3,round(.085*fps))
                    or (q[:,1,2]<.5).any() or not np.isfinite(q).all()):
                continue
            # Require actual back-toe stability, knee below the ankle, and
            # substantial relative depth drift on an otherwise fixed base.
            toe = q[2:,k+2]
            if (length(toe-toe[0]).max()>.015 or (q[-1,k+1]-q[-1,k])@up<.08
                    or np.ptp(q[2:,1,2])<.14 or np.ptp(q[2:,k,2])<.18):
                continue
            primary = xy[idx][:,[13,14]]
            other = alt[idx][:,[11,12]]
            seen = (scores[idx][:,[13,14]]>2.5)&(other[...,2]>.6)
            mismatch = length(primary-other[...,:2])*q[:,1,2:3]/focal
            if not (seen & np.isfinite(mismatch) & (mismatch<.085)).all():
                continue
            obs = .43*primary+.57*other[...,:2]
            solution = _solve(q,up,level,obs,side,focal,center,fps,gap)
            if solution is None:
                continue
            delta,points = solution
            shift[idx] = delta
            target[idx] = points
            used[idx[2:]] = True
    return shift,target,used
