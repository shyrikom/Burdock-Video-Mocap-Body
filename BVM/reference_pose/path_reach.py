"""Use a sustained, independently measured long reach to resolve a folded elbow."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags

from reference_pose.automatic_support import runs
from reference_pose.motion_path import differences, blocks
from reference_pose.path_constraints import indexed
from reference_pose.path_extension import bend
from reference_pose.path_support import length


def shoulder_reach(x, xy, scores, other, side, focal, fps):
    """Check projected length and independent evidence for a long reach.

    The two observations here are from separate pose estimators on the same
    image. They cannot resolve the flexion of a foreshortened upper arm.
    """
    n = len(x)
    empty = np.zeros(n)
    if xy is None or other is None or other.shape[1] <= 62:
        return empty, empty
    ids = np.array([5,7,9])+side
    trace = xy[:,ids]
    second = other[:,[5+side,7+side,(62,41)[side]]]
    arm = x[:,np.arange(13,16)+28*side]
    size = length(np.diff(arm,axis=1))
    scale = arm[:,0,2]/focal
    ratio = length(trace[:,0]-trace[:,2])*scale/size.sum(1)
    segment = length(np.diff(trace,axis=1))*scale[:,None]/size
    angle = bend(trace)
    other_angle = bend(second[...,:2])
    error = length(trace-second[...,:2])*scale[:,None]
    trusted = ((scores[:,ids].min(1)>2.1) & (second[:,:,2].min(1)>.48)
               & (error[:,2]<.082) & (error[:,:2].max(1)<.095))
    long = ((ratio>.875) & (ratio<1.18) & (segment.min(1)>.66)
            & (segment.max(1)<1.4) & (angle<20.) & (other_angle<27.))
    confirmed = trusted & long
    # One blurred image must not drive a new bend, nor certify a reach.
    eligible = np.zeros(n,bool)
    for lo,hi in runs(confirmed):
        if hi-lo>=max(3,round(.066*fps)):
            eligible[lo:hi] = True
    if not eligible.any():
        return empty,empty
    width = max(.6,.024*fps)
    evidence = eligible*np.clip((ratio-.84)/.105,.25,1.)
    influence = gaussian_filter1d(evidence,width)
    flexion = np.clip(.5*(angle+other_angle)+7.,13.,27.)
    target = gaussian_filter1d(flexion*evidence,width)/np.maximum(1.e-8,influence)
    return influence,np.deg2rad(target)


def arm_reach_terms(eq, path, points, jac, evidence, excluded):
    """Softly limit the actual bend angle, leaving swivel and twist free."""
    weight, target = evidence
    use = (weight>.075) & ~excluded
    if not use.any():
        return
    a, b = length(path.dirs[:,:2]).T
    # The elbow angle is encoded by shoulder-wrist distance. Near extension
    # the squared distance gives a well-conditioned one-sided penalty.
    limit = np.sqrt(a*a+b*b+2.*a*b*np.cos(target))
    ray = points[:,1]-path.start
    dist = length(ray)
    use &= dist<limit
    if not use.any():
        return
    along = blocks((ray[use]/np.maximum(dist[use,None],.01))[:,None])
    eq.add(dist[use]-limit[use],along@indexed(path,jac,1,use),.0045/weight[use])


def inverted_press(x, up, feet, hands, side, patch, evidence, fps):
    """Extend an arm during a one-hand inversion without moving a planted palm.

    The hand and both legs carry independent hard contacts. Move the inverted
    trunk only during the unsupported portion of the leg arc, and only when
    both estimates agree that the bearing arm has been shortened in depth.
    """
    n = len(x)
    out = np.zeros((n,3))
    _,hard,goal,_,intervals = patch
    valid = np.zeros(n,bool)
    for item in intervals:
        if item['kind']=='flat':
            valid[item['start']:item['end']+1] = True
    if not valid.any():
        return out
    arm = x[:,np.arange(13,16)+28*side]
    a,b = length(np.diff(arm,axis=1)).T
    axis = arm[:,0]-goal
    along = axis@up
    transverse = np.maximum(0.,(axis**2).sum(1)-along**2)
    confidence,target = evidence
    can_lift = valid & hard & ~feet.any(1) & ~hands[:,1-side] & (along>.32)
    use = can_lift & (confidence>.40)
    limit = a*a+b*b+2.*a*b*np.cos(target)
    desired = np.sqrt(np.maximum(0.,limit-transverse))-along
    if (use & (desired>.028)).sum() < max(3,round(.10*fps)):
        return out
    rate = 30./fps
    d2,d3 = differences(n,1,2),differences(n,1,3)
    weight = use*confidence
    normal = (diags(weight+.035) + (d2.T@d2)*1.55/rate**4 + (d3.T@d3)*1.4/rate**6).tocsc()
    amount = np.zeros(n)
    rhs = np.clip(desired,0.,.063)*weight
    feasible = np.maximum(0.,np.sqrt(np.maximum(0.,(a+b-.003)**2-transverse))-along)
    # Put an active reach bound back in the coupled solve. Clamping the
    # last point alone leaves a visible bounce in the head at release.
    free = can_lift.copy()
    for _ in range(6):
        if not free.any():
            break
        amount[free] = 0.
        amount[free] = spsolve(normal[free,:][:,free],(rhs-normal@amount)[free])
        bad = free & ((amount<0.) | (amount>feasible))
        if not bad.any():
            break
        amount = np.clip(amount,0.,feasible)
        free[bad] = False
    if (np.abs(np.diff(amount,n=2)).max()>.021*rate**2
            or np.abs(np.diff(amount)).max()>.032*rate):
        return out
    return up*amount[:,None]
