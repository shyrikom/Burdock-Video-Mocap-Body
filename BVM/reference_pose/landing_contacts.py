"""Detect short stationary toe patches between adjacent, visibly distinct flights."""
from dataclasses import dataclass

import numpy as np

from .automatic_support import runs
from .landing_observations import length


@dataclass
class FootSupport:
    fixed: np.ndarray
    shift: np.ndarray
    recovered: np.ndarray
    release: np.ndarray
    patches: list


def toe_centres(obs, side):
    weights = obs.foot_trust[:,side,1:3]
    position = (obs.feet[:,side,1:3]*weights[...,None]).sum(1)
    return position/np.maximum(weights.sum(1,keepdims=True),1.e-8), weights.max(1)


def stable_toes(obs, side, gaps):
    """Require agreement during the stop, independently of a previous 3D label."""
    fps = obs.fps
    foot, q = toe_centres(obs,side)
    good = (q>.3) & (obs.foot_trust[:,side,0]>.28)
    k = max(1,round(.034*fps))
    samples = np.arange(len(foot))
    a = np.maximum(0,samples-k)
    b = np.minimum(len(foot)-1,samples+k)
    speed = length(foot[a]-foot[b])*obs.scale*fps/np.maximum(1,b-a)
    stop = (good & good[a] & good[b] & (speed<.40) & (gaps[:,side]<.028))
    for i,j in runs(~stop):
        if i and j<len(stop) and j-i<=max(1,round(.024*fps)) and good[i:j].all() and (speed[i:j]<.68).all():
            stop[i:j] = True
    return foot, good, speed, stop


def patch_position(sole, up, center):
    """Track the same material on the sole throughout a planted interval."""
    altitude = sole[center]@up
    band = np.flatnonzero(altitude<altitude.min()+.006)
    return sole[:,band].mean(1)


def confirm_support(obs, skin, soles, gaps, state, cycles, active, protect):
    """Recover a lost stop only inside an actual rebound on a single foot.

    The initial contact map stays authoritative wherever it already supplies
    a lock. In a repeated hop the other foot has to remain clear of the floor.
    Use the forefoot in the image to establish time and a consistent patch of
    the decoded skin to establish the world-space position of the lock.
    """
    n = len(active)
    old = state>0
    fixed = old.copy() | ~active[:,None] | protect[:,None]
    shift = np.zeros((n,2,3))
    recovered = np.zeros((n,2),bool)
    release = np.zeros((n,2))
    patches = []
    fps,up = obs.fps,obs.up
    for side in (0,1):
        toe,good,speed,stop = stable_toes(obs,side,gaps)
        fixed[:,side] |= (stop & (gaps[:,side]<.010))
        if len(cycles)<2:
            continue
        anchors = []
        for a,b in runs(stop & active & ~protect):
            if b-a<max(3,round(.085*fps)):
                continue
            mid = (a+b-1)//2
            lo = max(0,a-round(.15*fps))
            hi = min(n,b+round(.15*fps))
            ending = (b==n and b-a>=.15*fps and len(anchors)>=2
                      and mid-cycles[-1][1]<.42*fps and mid>cycles[-1][1])
            if (np.median(gaps[a:b,1-side])<(.045 if ending else .060)
                    or np.any(old[a:b,1-side]) or not (ending or any(
                        top-.22*fps<=mid<=low+.10*fps for top,low in cycles))):
                continue
            center = np.median(toe[a:b],0)
            distance = length(toe-center)*obs.scale
            if (distance[a:b].max()>.045 or not good[mid]
                    or (distance[lo:hi][good[lo:hi]]>(.05 if ending else .11)).sum()<2):
                continue
            anchors.append((mid,center))
            # Do not invent a second anchor adjacent to a previous hard lock.
            if old[max(0,a-1):b+1,side].any():
                continue
            pos = patch_position(skin[a:b,soles[side]].astype(float),up,mid-a)
            offset = np.median(pos,axis=0)-pos
            offset -= (offset@up)[:,None]*up
            offset += (.003-gaps[a:b,side])[:,None]*up
            # The ankle may move during a toe pivot. Large depth repairs
            # require an independently steady, visible ankle *and* a quiet
            # shoe. At a cut no future frame can restrain extrapolation.
            extent = length(offset).max()
            correction = length(np.diff(offset,axis=0)).max()*fps
            if extent>.115 or correction>1.7:
                ankle = obs.feet[a:b,side,0]
                variation = length(ankle-ankle.mean(0))*obs.scale[a:b]
                if (variation.max()>.042 or obs.foot_trust[a:b,side,0].min()<.6
                        or extent>(.40 if ending else .145)
                        or correction>(6.5 if ending else 2.9)
                        or np.abs(offset[:,2]).max()<.86*extent):
                    continue
            if ending and (extent<.09 or length(offset[0])>.045):
                continue
            fixed[a:b,side] = True
            shift[a:b,side] = offset
            recovered[a:b,side] = True
            patches.append((side,int(a),int(b),int(mid)))
        # A brief, fast transfer can skim a plane for an entire stride in the
        # first solve. Estimate the clearance relative to the two stops. Only
        # request the part of the visible lift consistent with a moving toe.
        for (a,first),(b,last) in zip(anchors,anchors[1:]):
            if b-a>.78*fps or not active[a:b].all() or protect[a:b].any():
                continue
            tangent = last-first
            if length(tangent)*obs.scale[a]<.14:
                continue
            u = np.clip((toe[a:b]-first)@tangent/(tangent@tangent),0.,1.)
            base = first+u[:,None]*tangent
            raised = (toe[a:b]-base)@up[:2]*obs.scale[a:b]
            free = good[a:b] & ~fixed[a:b,side] & (speed[a:b]>.44)
            if (raised[free]>.022).sum()<max(2,round(fps*.043)):
                continue
            release[a:b,side] = np.where(free,np.clip(.76*raised-.006,0.,.085),0.)
    return FootSupport(fixed,shift,recovered,release,patches)
