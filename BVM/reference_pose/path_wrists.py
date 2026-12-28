"""Disentangle a single landmark claimed by both arms during a short crossing."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from reference_pose.automatic_support import runs
from reference_pose.path_support import length


def separate_wrists(target, trust, raw, score, independent, scale, fps):
    """Give a duplicated observation back to its confirmed anatomical side.

    An alias can help when the models swap left and right. It can also keep
    following the *other* wrist after both detectors have recovered it. Only
    undo this second case. The unseen wrist needs its own bracket of usable
    positions, and at least one separate measurement close to its predicted
    path. In particular, two hands together are not evidence of a mistake.
    """
    point = raw[:,9:11]
    alt = independent[:,[62,41]]
    fused = target[:,:,1]
    weights = trust[:,:,1]
    duplicate = ((length(fused[:,0]-fused[:,1]) < .12*scale)
                 & (weights.min(1) < .4))
    if not duplicate.any():
        return target, trust
    dst, quality = target.copy(), trust.copy()
    alt_xy = alt[...,:2]
    apart = length(alt_xy[:,0]-alt_xy[:,1]) > .22*scale
    visible = ((length(alt_xy-point) < .095*scale) & (alt[...,2] > .63)
               & (score[:,9:11] > 2.15))
    claimed = (visible & (length(alt_xy-fused)<.10*scale)
               & (weights<.40) & (weights[:,::-1]>.64))
    window = max(2,round(.095*fps))
    for lo,hi in runs(duplicate):
        if not lo or hi>=len(raw) or hi-lo>max(2,round(.22*fps)):
            continue
        for side in (0,1):
            other = 1-side
            ids = np.arange(lo,hi)
            seen = claimed[ids,side]
            if not (seen & apart[ids]).any():
                continue
            # Require the two ends of the hidden trajectory *on this side*.
            # A nearby sample on its own can be another copy of the same hand.
            other_track = fused[:,other]
            # An opposite model label is acceptable at the boundary when
            # the continuous track and the primary landmark both agree.
            measured = ((length(alt_xy-other_track[:,None])<.10*scale)
                        & (alt[...,2]>.63)).any(1)
            reliable = ((weights[:,other]>.73) & measured
                        & (length(point[:,other]-other_track)<.10*scale)
                        & (score[:,9+other]>2.15))
            indices = np.flatnonzero(reliable)
            left = indices[(indices<lo)&(indices>=lo-window)][-2:]
            right = indices[(indices>=hi)&(indices<hi+window)][:2]
            if not len(left) or not len(right):
                continue
            knots = np.r_[left,right]
            path = PchipInterpolator(knots,fused[knots,other],axis=0)(ids)
            # Check independent support for a distinct branch. Do not pinch
            # the path to an uncertain single-frame peak, or pin its depth.
            witness = alt_xy[ids,other]
            error = length(witness-path)/scale
            credible = apart[ids] & (alt[ids,other,2]>.52) & (error<.23)
            if not (credible & seen).any():
                continue
            candidate = path.copy()
            candidate[credible] += .36*(witness[credible]-path[credible])
            observed = .45*point[ids,side]+.55*alt_xy[ids,side]
            separate = length(observed-candidate)>.14*scale
            physical = length(candidate-target[ids,other,0])<.82*scale
            use = separate & seen & physical & np.isfinite(candidate).all(1)
            active = ids[use]
            dst[active,side,1] = observed[use]
            quality[active,side,1] = .97
            dst[active,other,1] = candidate[use]
            quality[active,other,1] = np.where(credible[use],.86,.71)
            # On the first frame after separation the body detector may
            # still have low confidence. Keep a measured recovery if it
            # joins the new branch *and* the next observation smoothly.
            for direction in (-1,1):
                if not len(active):
                    break
                anchor = active[0] if direction<0 else active[-1]
                i,j = anchor+direction,anchor+2*direction
                if (min(i,j)<0 or max(i,j)>=len(raw) or duplicate[i]
                        or not .50<weights[i,other]<.73 or weights[j,other]<.73
                        or score[i,9+other]<2.15 or alt[i,other,2]<.75
                        or length(alt_xy[i,other]-point[i,other])>.13*scale
                        or length(other_track[i]-alt_xy[i,other])>.085*scale):
                    continue
                prev = dst[anchor,other,1]
                diff = other_track[j]-2.*other_track[i]+prev
                if (length(diff) < .14*scale
                        and length(other_track[i]-prev)<.26*scale):
                    quality[i,other,1] = .82
    return dst, quality
