"""Disambiguate a surface hold from a false detection before trajectory fitting."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from reference_pose.automatic_support import runs
from reference_pose.limb_depth import project
from reference_pose.motion_path import differences, exp_rotation, log_rotation, transpose


def length(x):
    return np.linalg.norm(x, axis=-1)


def lift_free_sole(world,poses,native,heights,locked,up,fps):
    """Resolve small skin penetrations after evaluating the native foot.

    A proxy sole is not identical to the flexed mesh. A bounded, continuous
    vertical correction is permitted only in swing, with the original foot
    orientation and exact segment lengths. Never nudge the ground plane.
    """
    from reference_pose.contact import two_bone
    amount=np.zeros_like(heights)
    width=max(2,round(.055*fps))
    for side,(a,b,c) in enumerate(((68,69,70),(73,74,75))):
        free=~locked[:,side]
        h=heights[:,side]
        for lo,hi in runs(free):
            for k in np.flatnonzero((h[lo:hi]<.0008)&(h[lo:hi]>-.014))+lo:
                indices=np.arange(max(lo,k-width),min(hi,k+width+1))
                fade=.5+.5*np.cos(np.pi*(indices-k)/(width+1))
                amount[indices,side]=np.maximum(amount[indices,side],(.0017-h[k])*fade)
        for i in np.flatnonzero(amount[:,side]>0):
            hip,knee,ankle=world[i,[a,b,c],:3,3].astype(float)
            target=ankle+amount[i,side]*up
            upper,lower,knew,achieved,_=two_bone(hip,knee,ankle,target,world[i,a,:3,:3],world[i,b,:3,:3])
            if length(knew-knee)>.019 or length(achieved-target)>1.e-5:
                amount[i,side]=0.
                continue
            parent=world[i,1,:3,:3]
            for j,r in ((a,upper),(b,lower),(c,world[i,c,:3,:3])):
                poses[i,j-1]=native['orient_parent_t'][j].T@parent.T@r@native['orient'][j].T
                parent=r
    return amount


def false_palm_contacts(x, height, wrist_pixels, reliability, fps, focal, center):
    """A brief copy of the opposite planted hand, contradicted from both sides.

    The second hand can really touch down, even very briefly. In that case
    image evidence should move down to the floor too. Do not veto such a hold.
    """
    reject = np.zeros_like(height, dtype=bool)
    if wrist_pixels is None:
        return reject
    predicted = project(x, focal, center)
    for side in range(2):
        other = 1-side
        for lo, hi in runs(height[:,side] < .185):
            if not lo or hi == len(x) or hi-lo > max(2,round(fps*.105)):
                continue
            earlier, later = lo-1, hi
            if (height[[earlier,later],side].min() < .28
                    or height[lo:hi,other].max() > .21
                    or reliability[[earlier,later],side].min() < .71):
                continue
            patch = predicted[lo:hi,other]
            scale = x[lo:hi,side,2] / focal
            visible = wrist_pixels[lo:hi,side]
            anchors = wrist_pixels[[earlier,later],side]
            t = np.arange(1,hi-lo+1)[:,None]/(hi-lo+1.)
            interpolated = (1.-t)*anchors[0]+t*anchors[1]
            if (np.max(scale * length(predicted[lo:hi,side]-patch)) < .16
                    and np.min(scale * length(visible-patch)) > .23
                    and np.max(scale * length(visible-interpolated)) < .12):
                reject[lo:hi,side] = True
    return reject


def bridge_missing(path, missing):
    """Remove a mistracked sub-chain from both orientation and position priors."""
    for lo, hi in runs(missing):
        if not lo or hi >= path.n:
            continue
        fraction = np.arange(1,hi-lo+1)[:,None,None]/(hi-lo+1.)
        start = path.initial[lo-1]
        arc = log_rotation(path.initial[hi] @ transpose(start))
        path.initial[lo:hi] = exp_rotation(fraction*arc) @ start
        path.target[lo:hi] = (1.-fraction)*path.target[lo-1]+fraction*path.target[hi]


def isolated_heel_change(world, state, side, fps):
    """Reject a short false heel-only sample inside one identical flat hold.

    Return the previous donor index (or -1). A real roll, a foot moving
    through space, or a new orientation on exit is not an identical hold.
    """
    ankle = (70,75)[side]
    sole = world[:,ankle]
    result = np.full(len(sole),-1,dtype=int)
    codes = state[:,side]
    width = max(2,round(.08*fps))
    for lo,hi in runs(codes==2):
        if (hi-lo>max(1,round(.045*fps)) or lo<width or hi+width>len(sole)
                or (codes[lo-width:lo]!=3).any() or (codes[hi:hi+width]!=3).any()):
            continue
        a = sole[lo-1]
        both = np.concatenate((sole[lo-width:lo],sole[hi:hi+width]))
        if (length(both[:,:3,3]-a[:3,3]).max()>.004 or
                length(log_rotation(both[:,:3,:3]@a[:3,:3].T)).max()>np.deg2rad(2.)):
            continue
        d = length(sole[lo:hi,:3,3]-a[:3,3])
        excursion = length(log_rotation(sole[lo:hi,:3,:3]@a[:3,:3].T))
        if d.max()<.035 and excursion.max()>np.deg2rad(6.):
            result[lo:hi] = lo-1
    return result


def paired_landing_shift(x, state, gaps, up, fps, hands):
    """Recover common-mode approach in depth before a stable two-foot stance.

    This handles an ambiguous monocular scale change. Use only a long stable
    stance following flight, two independently quiet image rays, and a
    physically implausible common slide. Keep the confirmed stance and all
    hand contacts fixed. There is no per-frame ground re-estimation.
    """
    shift = np.zeros_like(x[:,1])
    feet = x[:,[70,75]]
    fixed = (state>0).any(1) | hands.any(1)
    airborne = (gaps>.06).all(1)
    count = len(x)
    near = (gaps<.045).all(1)
    anchors = (state>0).all(1) & near
    for a,b in runs(anchors):
        if b-a < max(4,round(.18*fps)) or a < max(6,round(.30*fps)):
            continue
        reference = feet[a:min(b,a+round(.15*fps))].mean(0)
        # Do not use an active step or an ongoing pivot as an anchor.
        if length(feet[a:min(b,a+round(.15*fps))]-reference).max() > .053:
            continue
        image = feet[:a,:,:2]/feet[:a,:,2:]
        error = length((image-reference[:,:2]/reference[:,2:])*feet[:a,:,2:])
        slide = reference[:,2]-feet[:a,:,2]
        plausible = (~fixed[:a] & near[:a] & (error.max(1)<.175)
                     & (np.ptp(slide,axis=1)<.24))
        # A palm arriving immediately before the stance is another fixed
        # boundary. Do not move it when extending the foot anchor backwards.
        stop = a
        while (stop > max(1,a-round(.13*fps)) and hands[stop-1].any()
               and near[stop-1] and abs(slide[stop-1]).max()<.105):
            stop -= 1
        i = stop
        while i > max(0,a-round(fps*.5)) and plausible[i-1]:
            i -= 1
        if stop-i < max(3,round(.12*fps)):
            continue
        target = slide[i:stop].mean(1)
        peak = np.abs(target).max()
        if (peak < .24 or peak > .105*reference[:,2].mean()
                or np.abs(target[0]) < .70*peak):
            continue
        start = max(0,i-round(.52*fps))
        last = np.flatnonzero(fixed[start:i])
        if len(last):
            start += last[-1]+1
        if i-start < .28*fps or airborne[start:i].sum() < .18*fps:
            continue
        # Smooth the entire approach to the established depth, including the
        # first contact, with hard zero shifts at both ends of the interval.
        ind = np.arange(start,a+min(3,b-a))
        n = len(ind)
        d2 = differences(n,1,2)
        d3 = differences(n,1,3)
        vel = differences(n,1,1)
        rate = 30./fps
        z = x[ind,1,2]
        h = i-start
        k = stop-start
        weight = np.full(n,1./.60**2)
        weight[h:k] = 1./.018**2
        rhs = np.zeros(n)
        rhs[h:k] = weight[h:k]*target
        # Penalize acceleration of the resulting root and any extra change
        # to the measured approach speed. The trusted stance is immutable.
        regularizer = ((d2.T@d2)/(.011*rate**2)**2 +
                       (d3.T@d3)/(.007*rate**3)**2)
        rhs -= regularizer@z
        normal = sparse.diags(weight)+regularizer+(vel.T@vel)/(.094*rate)**2
        free = np.arange(2,k)
        amount = np.zeros(n)
        amount[free] = spsolve(normal.tocsc()[free,:][:,free],rhs[free])
        if np.abs(amount).max() > min(1.1,.11*z.min()):
            continue
        lateral = amount*x[ind,1,0]/z
        if abs(up[1]) < .65:
            continue
        vertical = -(lateral*up[0]+amount*up[2])/up[1]
        delta = np.column_stack((lateral,vertical,amount))
        # While airborne, stay close to the observed torso ray rather than
        # magnifying its image excursion high above the ground.
        blend = np.clip((gaps[ind].min(1)-.06)/.45,0.,1.)
        blend = blend*blend*(3.-2.*blend)
        delta[:,1] += blend*(amount*x[ind,1,1]/z-vertical)
        if np.min(gaps[ind].min(1)+delta@up)<-.001:
            continue
        if length(np.diff(delta,n=2,axis=0)).max()>.057*rate**2:
            continue
        shift[ind] = delta
    return shift
