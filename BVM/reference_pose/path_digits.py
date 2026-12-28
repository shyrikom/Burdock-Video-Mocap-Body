"""Use corroborated visible knuckle directions without disturbing palm support."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve

from reference_pose.automatic_support import runs
from reference_pose.motion_path import blocks, differences, exp_rotation, log_rotation
from reference_pose.path_constraints import indexed
from reference_pose.path_support import length


def palm_rays(path, xy, scores, side, target, trust, excluded, focal, fps):
    """Use the wrist to metacarpal direction, independent of actor position.

    A tracked wrist can be correct even when the hand detector jumped to
    the opposite side. Require proximity to the tracked wrist, four visible
    knuckles, enough projected length and a consistent short run.
    """
    if xy is None or target is None or xy.shape[1]<133:
        return None
    base=91+21*side
    ids=base+np.array([5,9,13,17])
    wrist=xy[:,base]
    delta=xy[:,ids].mean(1)-wrist
    size=length(delta)
    axis=delta/np.maximum(size[:,None],.1)
    scale=path.target[:,1,2]/focal
    metacarpal=length(path.dirs[:,2])
    near=length(wrist-target[:,1])*scale
    evidence=np.minimum(scores[:,ids].min(1),scores[:,base])
    strong=((trust[:,1]>.78)&(near<.075)&(evidence>3.0)&(~excluded)
            &(size*scale>.40*metacarpal)&(size*scale<1.6*metacarpal))
    linked=(axis[1:]*axis[:-1]).sum(1)>.74
    linked &= strong[1:]&strong[:-1]
    allow=np.zeros(len(wrist),bool)
    for a,b in runs(linked):
        if b-a+1<max(3,round(.065*fps)):
            continue
        allow[a:b+1]=True
    if not allow.any():
        return None
    weight=allow*np.clip((evidence-2.8)/1.5,.25,1.)
    # Fit a denoised 2D direction only, never infer a front/back flip
    # from a 2D measurement or ask the palm to exceed its bone length.
    observed=axis*np.minimum(size*scale,.96*metacarpal)[:,None]
    width=max(.55,.017*fps)
    ray=gaussian_filter1d(observed*weight[:,None],width,axis=0)
    ray/=np.maximum(1.e-6,gaussian_filter1d(weight,width))[:,None]
    return allow, ray, weight


def palm_terms(eq,path,p,jac,evidence):
    if evidence is None:
        return
    valid,ray,weight=evidence
    # Keep the residual in camera metres at the wrist depth.
    hand=p[valid,2]; wrist=p[valid,1]
    ratio=wrist[:,2]/hand[:,2]
    vec=hand[:,:2]/hand[:,2:]
    error=hand[:,:2]*ratio[:,None]-wrist[:,:2]-ray[valid]
    tangent=np.broadcast_to(np.eye(2,3),(len(hand),2,3)).copy()
    tangent[:,:,2]=-vec
    d=blocks(tangent*ratio[:,None,None])@indexed(path,jac,2,valid)
    d-=blocks(tangent)@indexed(path,jac,1,valid)
    eq.add(error,d,.0075/weight[valid,None])


def soften_digits(poses, wrist, fixed, fps):
    """Damp isolated, uncorroborated finger curl jitter in joint space.

    Fixed contacts and roll intervals are Dirichlet boundaries. Small rotations
    near the pi cut are skipped instead of being averaged across the branch.
    """
    q=poses[:,wrist:wrist+24]
    if len(q)<7:
        return
    y=log_rotation(q)
    active=(length(y).max(0)<np.deg2rad(155.)) & (
            length(np.diff(y,n=2,axis=0)).max(0)>np.deg2rad(2.)*(30./fps)**2)
    if not active.any() or fixed.all():
        return
    d=differences(len(q),1,2)
    smooth=1.9*(fps/30.)**4*(d.T@d)
    normal=eye(len(q),format='csc')+smooth
    use=~fixed
    selected=y[:,active].reshape(len(q),-1)
    change=spsolve(normal[use,:][:,use],-(smooth@selected)[use])
    change=change.reshape(use.sum(),-1,3)
    out=y[:,active].copy()
    out[use]+=change*np.minimum(1.,np.deg2rad(12.)/np.maximum(1.e-8,length(change)))[...,None]
    q[np.ix_(use,active)]=exp_rotation(out[use])
