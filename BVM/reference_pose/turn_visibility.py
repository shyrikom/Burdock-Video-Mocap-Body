"""Infer turn timing from the two visible edges of a rear occlusion."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .head_balance import TRAGUS
from .head_profile import yaw_axis,wrap


def turn_delta(world,vertices,points,observations,up,focal,fps,pitch):
    """Only retime the portion of a full turn with two confirmed profiles.

    A hidden nose cannot locate the head. On each side of a crossing, use
    the horizontal ear-to-face distance while both trackers agree. Rebuild
    the small yaw residual through the blind part without filtering the pose.
    """
    n=len(world)
    zero=np.zeros(n)
    if (n<9 or not np.isfinite(fps) or fps<=0 or len(observations)!=n or
            not all(len(row.get('scores',()))>=5 for row in observations)):
        return zero,{}
    head=world[:,7]
    center=head[:,:3,3].astype(float)
    R=head[:,:3,:3].astype(float)
    yaw=yaw_axis(up)
    theta=wrap(yaw(R[:,:,1])-yaw(-center))
    crossings=np.flatnonzero(np.abs(np.diff(theta))>np.pi)
    if not len(crossings):return zero,{}
    ear=vertices[:,TRAGUS].mean(axis=2)
    near=np.argmin(ear[:,:,2],axis=1)
    ids=np.arange(n)
    turn=Rotation.from_rotvec(pitch[:,None]*R[:,:,2]).as_matrix()
    eye=world[ids,10+near,:3,3]+.010*R[:,:,1]
    xyz=(np.stack([vertices[:,4512],eye,ear[ids,near]],axis=1)-center[:,None])@turn.transpose(0,2,1)
    # Project local right onto the image, with camera roll accounted for.
    right=np.cross(center,up)[:,:2]
    right/=np.maximum(1.e-6,np.linalg.norm(right,axis=1))[:,None]
    def span(x):
        return np.sum((.72*x[:,0]+.28*x[:,1]-x[:,2])*right,axis=1)
    def estimate(d):
        offset=Rotation.from_rotvec(d*up).as_matrix()
        pts=xyz@offset.swapaxes(-1,-2)+center[:,None]
        return span(pts[:,:,:2]*focal/np.maximum(.001,pts[:,:,2:]))
    model=estimate(0.)
    slope=(estimate(.04)-estimate(-.04))/.08
    observed=np.array([row['xy'][:5] for row in observations],dtype=float)
    scores=np.array([row['scores'][:5] for row in observations],dtype=float)
    group=np.stack([np.zeros_like(near),1+near,3+near],axis=1)
    first=span(observed[ids[:,None],group])
    second=span(points[ids[:,None],group,:2])
    size=np.linalg.norm(xyz[:,0]-xyz[:,2],axis=1)*focal/np.maximum(.001,center[:,2])
    sigma=np.maximum(1.,size)
    sign=np.sign(theta)
    usable=(size>15.)&(slope<-.42*sigma)&(R[:,:,0]@up>.76)
    usable&=(np.abs(theta)>np.deg2rad(84.))&(np.abs(theta)<np.deg2rad(153.))
    usable&=(np.min(scores[ids[:,None],group],axis=1)>4.2)&(np.min(points[ids[:,None],group,2],axis=1)>.72)
    usable&=(np.minimum(sign*first,sign*second)>.21*sigma)&(np.maximum(abs(first),abs(second))<1.2*sigma)
    usable&=(np.abs(first-second)<.13*sigma)
    # Past profile, trust a visible ear and nose over a prediction of the
    # occiput. Avoid sharpening a turn from a guessed far ear or hidden eye.
    difference=(.5*(first+second)-model)
    response=difference/np.where(usable,slope,1.)
    usable&=(sign*response<-.045)&(np.abs(response)<.48)&(sign*(first-model)>.04*sigma)&(sign*(second-model)>.04*sigma)
    fit=zero.copy()
    weight=zero.copy()
    accepted=[]
    extent=max(5,round(.32*fps))
    for edge in crossings:
        direction=sign[edge]
        lo,hi=max(0,edge-extent+1),min(n,edge+extent+1)
        # Require a turn into the back and out again within a physical
        # window. Reject looking almost directly away for the whole shot.
        phase=direction*wrap(theta-np.pi)
        left=np.flatnonzero((ids>=lo)&(ids<=edge)&(phase<np.deg2rad(-76.)))
        right_edge=np.flatnonzero((ids>edge)&(ids<hi)&(phase>np.deg2rad(76.)))
        if not len(left) or not len(right_edge):continue
        a,b=left[-1],right_edge[0]
        speed=np.diff(phase[a:b+1])
        if speed.min()<-.04 or speed.max()>.80:continue
        use=usable&(ids>=a)&(ids<=b)
        if not (np.any(use&(ids<=edge)) and np.any(use&(ids>edge))):continue
        if use.sum()<max(4,round(.07*fps)):continue
        weight[use]=1.
        fit[use]=np.clip(response[use],-.32,.32)
        accepted.append((int(a),int(edge),int(b),float(direction)))
    if not accepted:return zero,{}
    # Penalize curvature of the correction only. Pin its tails to zero
    # when normal profile/front cues take over.
    acc=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    matrix=diags(weight+.14)+.110*(fps/30.)**4*(acc.T@acc)
    delta=spsolve(matrix.tocsc(),weight*fit)
    # At the limit of a look over the shoulder, the remaining image
    # discrepancy can come from the torso. Do not put it all into the neck.
    chest=world[:,4,:3,:3].swapaxes(1,2).astype(float)
    face=turn@R
    def excursion(x):
        basis=chest@Rotation.from_rotvec(x*up).as_matrix()@face
        return Rotation.from_matrix(basis).magnitude()
    initial=excursion(0.)
    ceiling=np.maximum(np.deg2rad(83.),initial+.01)
    if np.any(excursion(delta[:,None])>ceiling):
        from scipy.optimize import minimize
        matrix=matrix+.16*(fps/30.)**4*(acc.T@acc)
        bounds=[]
        for side in (-1.,1.):
            lo=zero.copy()
            hi=np.full(n,.34)
            for _ in range(10):
                check=(lo+hi)*.5
                safe=excursion(side*check[:,None])<=ceiling
                lo[safe]=check[safe]
                hi[~safe]=check[~safe]
            bounds.append(side*lo)
        def objective(x):
            m=matrix@x
            return float(x@(.5*m-weight*fit)),m-weight*fit
        ans=minimize(objective,delta,method='L-BFGS-B',jac=True,bounds=list(zip(*bounds)),
                     options=dict(maxiter=160,ftol=1.e-8))
        if not ans.success:return zero,{}
        delta=ans.x
    delta=delta**3/(delta**2+.009**2)
    if np.max(excursion(delta[:,None])-ceiling)>.012:return zero,{}
    if not np.isfinite(delta).all():return zero,{}
    before=np.abs(difference)
    after=np.abs(.5*(first+second)-estimate(delta[:,None]))
    index=weight>0
    if after[index].mean()>.80*before[index].mean():return zero,{}
    for a,edge,b,sign in accepted:
        speed=sign*wrap(np.diff(theta[a:b+1]+delta[a:b+1]))
        if speed.min()<-.05 or speed.max()>1.45*np.max(np.abs(wrap(np.diff(theta[a:b+1])))):return zero,{}
    return delta,dict(reliable=int(weight.sum()),turns=len(accepted), crossings=[row[1] for row in accepted],
                      error_px=[round(float(g[index].mean()),3) for g in (before,after)],
                      max_yaw_change_deg=round(float(np.degrees(abs(delta).max())),3))
