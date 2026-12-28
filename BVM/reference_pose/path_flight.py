"""Preserve the arched body path in the flight into a hand support."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.limb_depth import project
from reference_pose.motion_path import blocks, differences
from reference_pose.path_constraints import indexed
from reference_pose.path_support import length


def flight_crossings(leg, primary, scores, secondary, focal, fps, free_arc):
    """Resolve a front/back ambiguity as a limb crosses the viewing plane.

    Near full projected length, either sign of the axial component can give
    nearly the same pixels. Use two detectors and both temporal boundaries.
    Keep signed depths at the boundaries, including genuine foreshortening.
    A side view alone is insufficient evidence for changing an animation.
    """
    if secondary is None or primary is None or not free_arc.any():
        return []
    if (leg.shape!=(len(free_arc),3,3) or primary.shape!=leg.shape[:2]+(2,)
            or scores.shape!=leg.shape[:2] or secondary.shape!=leg.shape):
        raise ValueError("Expected one hip/knee/ankle triplet per source frame")
    bones = np.diff(leg,axis=1)
    lengths = length(bones)
    if lengths.min()<1.e-5 or (leg[:,0,2]<=0.).any():
        return []
    ray = leg[:,0]/length(leg[:,0])[:,None]
    axial = (bones*ray[:,None]).sum(-1)/lengths
    scale = leg[:,0,2,None]/focal
    second = secondary[:,:,:2]
    observed = ((length(primary-second)*scale<.097) &
                (secondary[:,:,2]>.45) & (scores>2.15))
    ratio = [length(np.diff(a,axis=1))*scale/lengths for a in (primary,second)]
    long = np.minimum(*ratio)
    good = (observed[:,1:] & observed[:,:-1] & (long>.88)
            & (np.maximum(*ratio)<1.25) & free_arc[:,None])
    events = []
    for k in range(2):
        usable = good[:,k].copy()
        for a,b in runs(~usable):
            if a and b<len(leg) and b-a<=max(1,round(.06*fps)) and free_arc[a:b].all():
                usable[a:b] = True
        for a,b in runs(usable):
            valid = good[a:b,k]
            if (a<2 or b>len(leg)-2 or valid.sum()<max(4,round(.133*fps))
                    or (valid & (long[a:b,k]>.96)).sum()<2):
                continue
            before,after = axial[a-2:a,k],axial[b:b+2,k]
            left,right = np.mean(before),np.mean(after)
            # A launch or contact outside this free interval must not be the
            # only evidence for a change of side. Confirm both signs using
            # the visible samples inside the same uninterrupted free arc.
            visible = axial[a:b,k][valid]
            if left*np.mean(visible[:2])<=0. or right*np.mean(visible[-2:])<=0.:
                continue
            if (left*right>-.04 or np.max(abs(axial[a:b,k]))>.72
                    or max(abs(left),abs(right))>.75 or np.ptp(before)>.18 or np.ptp(after)>.18):
                continue
            t = np.arange(1,b-a+1,dtype=float)/(b-a+1)
            blend = np.minimum(1.,4.*np.minimum(t,1.-t))
            blend = blend**2*(3.-2.*blend)
            signed = axial[a:b,k]
            target = signed+blend*(left+t*(right-left)-signed)
            if np.max(abs(target-signed))<.08:
                continue
            events.append((k,slice(a,b),ray[a:b],target,blend,lengths[a:b,k]))
    return events


def prepare_crossings(path, desired, events):
    """Select a continuous initial rotation without moving an observed image ray."""
    if not events:
        return
    amount = np.zeros((path.n,path.m))
    for k,ix,axis,axial,blend,segment in events:
        old = (path.initial[ix,k]@path.dirs[ix,k,:,None])[...,0]
        tangent = old-(old*axis).sum(1)[:,None]*axis
        goal = (axis*axial[:,None]+tangent*
                (np.sqrt(1.-axial**2)/np.maximum(1.e-7,length(tangent)))[:,None])
        adjust = np.array([between(a,b) for a,b in zip(old,goal)])
        path.initial[ix,k] = adjust@path.initial[ix,k]
        amount[ix,k:] = np.maximum(amount[ix,k:],blend[:,None])
    active = amount>0.
    depth = path.positions(path.initial)[...,2]
    factor = depth[active]/np.maximum(.1,desired[...,2][active])
    desired[active] *= (1.+amount[active]*(factor-1.))[:,None]


def crossing_terms(eq, path, points, jac, events):
    """Soft camera-axis prior. Reprojection, limb length and contacts still apply."""
    for k,ix,axis,axial,blend,segment in events:
        bone = points[ix,k]-(points[ix,k-1] if k else path.start[ix])
        derivative = indexed(path,jac,k,ix)
        if k:
            derivative -= indexed(path,jac,k-1,ix)
        eq.add((bone*axis).sum(-1)-axial*segment,
               blocks(axis[:,None,:])@derivative,.095*segment/blend)


def independent_lifts(proposal, *existing):
    """Drop only the lift whose own interval overlaps another root solve.

    The smoothing system leaves small non-zero values at the ends of a
    reach. Comparing them to exact zero can switch off an entire flight.
    A quarter millimetre is below the decoded skin clearance tolerance.
    Never split a continuous lift at a conflicting sample.
    """
    result = proposal.copy()
    for lo, hi in runs(np.any(proposal != 0., axis=1)):
        if any(np.any(length(offset[lo:hi]) > .00025) for offset in existing):
            result[lo:hi] = 0.
    return result


def airborne_arch(x, xy, scores, alt, up, focal, center, fps, feet, patches, bearing, contact_lift):
    """Recover missing hip elevation between last toe-off and the first palm pin.

    Restrict the correction to an actual reversal of the trunk direction,
    visible hip and shoulder pairs, and an interval without ground contacts.
    A translated camera or a single mistracked pelvis is not an arch.
    """
    delta = np.zeros_like(x[:,1])
    if alt is None or xy is None or up[1] > -.84:
        return delta
    full = np.zeros(len(x),bool)
    protected = feet.any(1)
    for side,(mask,hard,_,_,intervals) in enumerate(patches):
        protected |= hard | (bearing[:,side] & ~mask)
        for item in intervals:
            if item['kind']=='flat':
                full[item['start']] = True
    if not full.any():
        return delta
    def residual(pair, k, j):
        coords = xy[:,k:k+2]
        estimate = alt[:,j:j+2]
        body = x[:,pair]
        scale = body[...,2].mean(1)/focal
        diff = length(coords.mean(1)-estimate[...,:2].mean(1))*scale
        known = (diff<.105) & (scores[:,k:k+2].min(1)>2.) & (estimate[...,2].min(1)>.46)
        ray = project(body,focal,center).mean(1)
        marker = (.45*coords+.55*estimate[...,:2]).mean(1)
        return (marker-ray)*scale[:,None],known
    hips,ok = residual([68,73],11,9)
    chest,seen = residual([13,41],5,5)
    valid = ok & seen & (length(hips)<.34) & (length(chest)<.16)
    bend = (hips-chest)@up[:2]
    direction = (x[:,1]-x[:,4])@up
    rate = 30./fps
    for lo,hi in runs(~protected):
        if lo==0 or hi>=len(x) or not full[hi] or not feet[lo-1].any():
            continue
        if hi-lo<max(5,round(fps*.125)) or hi-lo>.55*fps:
            continue
        if direction[lo]>=-.035 or direction[hi]<=.035:
            continue
        indices = np.arange(lo,hi)
        use = valid[indices] & (bend[indices]>.09)
        if use.sum()<max(3,round(.09*fps)) or (bend[indices][use].max()<.14):
            continue
        # Continue the centre curve into the first portion of the hand
        # stance. The arm endpoint stays fixed. Its shoulder is constrained
        # separately in the spine solve so the hips need not stop abruptly.
        stop = hi
        while (stop < min(len(x),hi+round(.15*fps)) and not feet[stop].any()
               and sum(int(patch[1][stop]) for patch in patches)==1):
            stop += 1
        # Reserve two short transition knots during push-off only where
        # the legs have slack. Foot locations remain hard IK constraints.
        begin = lo
        for entry in range(lo-1,max(-1,lo-1-round(.065*fps)),-1):
            if bearing[entry].any():
                break
            legs = x[entry,[[68,69,70],[73,74,75]]]
            slack = length(np.diff(legs,axis=1)).sum(1)-length(legs[:,2]-legs[:,0])
            if (slack[feet[entry]]<.065).any():
                break
            begin = entry
        indices = np.arange(begin,stop)
        n = stop-begin+6
        weight = np.zeros(n)
        weight[3:-3] = valid[indices]
        target = np.zeros((n,2))
        # Only ask for the measured component away from the shoulder line.
        # Bias away from a single noisy hip and towards the known boundaries.
        target[3:-3] = hips[indices]-.15*chest[indices]
        target[3:-3] *= np.clip(bend[indices,None]/.08,0.,1.)
        target[3+hi-begin:-3] = contact_lift[hi:stop,:2]
        target = np.clip(target,[-.12,-.23],[.12,.23])
        d2,d3 = differences(n,1,2),differences(n,1,3)
        normal = (diags(weight+.055)+(d2.T@d2)*3./rate**4+(d3.T@d3)*6./rate**6).tocsc()
        # At impact the next three knots may already carry a lift from
        # the arm-length solve. Solve to its velocity through the boundary.
        out = contact_lift[np.clip(np.arange(begin-3,stop+3),0,len(x)-1)].copy()
        out[3:-3] = 0.
        rhs = weight[:,None]*target - normal@out[:,:2]
        out[3:-3,:2] = spsolve(normal[3:-3,3:-3],rhs[3:-3])
        if (length(np.diff(out,n=2,axis=0)).max() > .055*rate**2 or
                length(np.diff(out,axis=0)).max() > .085*rate or
                (out@up).min()<-.002):
            continue
        leg = x[indices][:,[[68,69,70],[73,74,75]]]
        reach = length(np.diff(leg,axis=2)).sum(2)
        demand = length(leg[:,:,0]+out[3:-3,None]-leg[:,:,2])
        if ((demand > reach-.004) & feet[indices]).any():
            continue
        delta[indices] = out[3:-3]-contact_lift[indices]
    return delta
