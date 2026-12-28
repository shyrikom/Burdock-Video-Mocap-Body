"""Recover visible straight-leg phases and the supporting pelvis projection."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy import sparse

from reference_pose.automatic_support import runs
from reference_pose.limb_depth import project
from reference_pose.motion_path import blocks, differences, Equations, log_rotation, log_jacobian
from reference_pose.path_support import length


def bend(x):
    d = np.diff(x,axis=-2)
    d = d/np.maximum(length(d)[...,None],1.e-6)
    return np.rad2deg(np.arccos(np.clip((d[...,1,:]*d[...,0,:]).sum(-1),-1.,1.)))


def extension_evidence(x, xy, score, independent, state, focal, fps):
    """Straight in the image alone is inconclusive. Require sustained
    projected length, visible endpoints and agreement on the trajectory.
    """
    ext = np.zeros((len(x),2))
    if independent is None or xy is None:
        return ext
    for side in range(2):
        ids = np.array([11,13,15])+side
        model = x[:,68+5*side:71+5*side]
        whole = length(np.diff(model,axis=1)).sum(1)
        scale = model[:,0,2]/(focal*whole)
        obs = xy[:,ids]
        alt = independent[:,ids-2]
        ratio = length(obs[:,2]-obs[:,0])*scale
        angle = bend(obs)
        agrees = ((length(alt[:,2,:2]-obs[:,2])*scale < .13) &
                  (length(alt[:,1,:2]-obs[:,1])*scale < .15) &
                  (alt[:,2,2]>.43))
        seen = (score[:,ids].min(1)>2.05)&(score[:,ids[2]]>2.45)
        straight = (angle < 20.) & (ratio>.70) & (ratio<1.24) & seen
        strong = (straight & agrees & (bend(alt[:,:,:2])<24.))
        # A brief independently supported long reach may have a foreshortened
        # portion. Recover that portion only inside the same free-leg arc.
        possible = straight & (state[:,side]<=0)
        for a,b in runs(~possible):
            if a and b<len(x) and b-a <= max(1,round(.055*fps)) and (state[a:b,side]<=0).all():
                possible[a:b] = True
        for a,b in runs(possible):
            support = strong[a:b].sum()
            if b-a<max(4,round(.088*fps)) or support<max(2,round(.04*fps)):
                continue
            # There is nothing to correct on an already extended limb.
            if np.median(bend(model[a:b])) < 34.:
                continue
            if np.max(ratio[a:b])<.86 and support < .60*(b-a):
                continue
            ext[a:b,side] = .74+.26*strong[a:b]
        ext[:,side] = gaussian_filter1d(ext[:,side],max(.6,.024*fps))
        ext[state[:,side]>0,side] = 0.
    return ext


def extension_terms(eq,path,local,lj,confidence):
    # SOMA knee flexion is about local X. Do not collapse it to zero.
    # Keep a small bend margin for a continuous exit from extension.
    use = confidence>.025
    if not use.any():
        return
    v = log_rotation(local[:,1])
    # A sideways fold cannot stand in for restored knee extension. Exclude
    # only the axial rotation about the shank from the bend magnitude.
    vector = v.copy()
    vector[:,1] = 0.
    theta = length(vector)
    excess = theta-np.deg2rad(9.)
    use &= excess>0.
    if not use.any():
        return
    rows = (np.flatnonzero(use)[:,None]*path.k*3+3+np.arange(3)).ravel()
    direction = vector[use]/theta[use,None]
    jac = blocks(direction[:,None,:]@log_jacobian(v[use]))@lj[rows]
    eq.add(excess[use],jac,np.deg2rad(3.)/confidence[use])


def align_hips(x, xy, score, independent, evidence, fixed, hands, focal, center, fps):
    """Change the root only for coherent pelvis drift during a confirmed reach.

    A shifted pelvis can leave both the ankle and knee perfectly aligned yet
    manufacture a folded leg in depth. Correct the common part of the error
    on both sides while reserving the original planted ankle reach.
    """
    zero = np.zeros_like(x[:,1])
    if not np.any(evidence>.35):
        return zero
    hips = x[:,[68,73]]
    anchor = xy[:,11:13]
    other = independent[:,9:11]
    original = project(hips,focal,center)
    scale = hips[:,:,2:]/focal
    trusted = ((length((anchor-other[:,:,:2])*scale)<.115)
               & (score[:,11:13]>2.) & (other[:,:,2]>.32)).all(1)
    residual = ((.56*anchor+.44*other[:,:,:2]-original)*scale).mean(1)
    radius = length(residual)
    valid = trusted & (radius<.23)
    reach = evidence.max(1)
    if np.count_nonzero((reach>.30)&valid&(radius>.065))<max(3,round(.05*fps)):
        return zero
    n = len(x)
    rate = 30./fps
    target = np.column_stack((residual,np.zeros(n)))
    # A modest vertical dead band accounts for different pelvis landmarks.
    target[:,1] -= np.clip(target[:,1],-.025,.025)
    influence = np.clip(gaussian_filter1d(reach,max(1.,.093*fps))*1.7,0.,1.)
    active = (influence>.01) & ~hands.any(1)
    if not active.any():
        return zero
    target *= influence[:,None]
    ankles = x[:,[70,75]]
    legs = x[:,[[68,69,70],[73,74,75]]]
    full = length(np.diff(legs,axis=2)).sum(2)
    old = length(hips-ankles)
    limit = np.maximum(old,full-.009)
    identity = sparse.eye(n*3,format='csr')
    d2,d3 = (differences(n,3,k) for k in (2,3))
    delta = zero.copy()
    precision = .016/np.maximum(.025,valid*influence)
    for _ in range(7):
        eq = Equations(n*3)
        eq.add(delta-target,identity,precision[:,None],robust=5.)
        eq.add(delta,identity,np.array([.063,.072,.001]))
        eq.add(np.diff(delta,axis=0),differences(n,3,1),.024*rate)
        eq.add(np.diff(delta,n=2,axis=0),d2,.0062*rate**2)
        eq.add(np.diff(delta,n=3,axis=0),d3,.0034*rate**3)
        for side in range(2):
            arm = hips[:,side]+delta-ankles[:,side]
            dist = length(arm)
            over = (dist>limit[:,side])&fixed[:,side]
            if over.any():
                axes = blocks((arm[over]/dist[over,None])[:,None,:])
                eq.add(dist[over]-limit[over,side],axes@identity[np.repeat(over,3)],.0003)
        delta += eq.step(np.repeat(active,3),1.)
    delta[:,2] = 0.
    if (length(delta).max()>.16 or length(np.diff(delta,n=2,axis=0)).max()>.017*rate**2
            or np.any((length(hips+delta[:,None]-ankles)>full+1.e-6)&fixed)):
        return zero
    return delta
