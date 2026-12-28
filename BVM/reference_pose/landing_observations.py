"""Time the fall, compression and rebound from visible motion, before fitting a pose.

All distances in this module are camera metres. The detected events belong to
an ordered capture (positions in the arrays, not original movie time codes).
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .automatic_support import runs


def length(v):
    return np.linalg.norm(v, axis=-1)


@dataclass
class ObservedMotion:
    torso: np.ndarray
    trust: np.ndarray
    feet: np.ndarray
    foot_trust: np.ndarray
    scale: np.ndarray
    fps: float
    up: np.ndarray
    height: np.ndarray
    vertical_trust: np.ndarray = None


def _pair(a, b, wa, wb, scale, limit):
    clean = np.isfinite(a).all(-1) & np.isfinite(b).all(-1) & np.isfinite(wa) & np.isfinite(wb)
    diff = length(a-b)*scale
    trust = (np.clip((wa-1.55)/1.55, 0., 1.) * np.clip((wb-.41)/.37, 0., 1.)
             * np.clip((limit-diff)/(.65*limit), 0., 1.))
    return np.where(clean[..., None], .43*a+.57*b, 0.), np.where(clean, trust, 0.)


def observe(x, xy, scores, alt, up, plane, focal, fps):
    """Two independent estimates. Never turn an invisible point into a zero target."""
    if (len(x)<max(12, round(fps*.5)) or not 12<=fps<=125 or up[1]>-.77
            or not np.isfinite(x).all() or focal<=0 or np.min(x[:,1,2])<.25):
        return None
    scale = x[:,1,2]/focal
    a, b = [11,12,5,6], [9,10,5,6]
    estimate, q = _pair(xy[:,a],alt[:,b,:2],scores[:,a],alt[:,b,2],scale[:,None],.108)
    torso = estimate.reshape(len(x),2,2,2).mean(2)
    trust = q.reshape(len(x),2,2).min(2)
    # On a deep squat the two predictors can disagree on the width of the
    # pelvis in a loose garment while both still see the same descent.
    # Measure agreement along gravity separately for the vertical fit only.
    down = -up[:2,None]/length(up[:2])
    _,qy = _pair(xy[:,a]@down,alt[:,b,:2]@down,scores[:,a],alt[:,b,2],scale[:,None],.108)
    vertical = qy.reshape(len(x),2,2).min(2)
    a = [[15,17,18,19],[16,20,21,22]]
    b = [[13,15,16,17],[14,18,19,20]]
    feet, foot_trust = _pair(xy[:,a],alt[:,b,:2],scores[:,a],alt[:,b,2],scale[:,None,None],.085)
    return ObservedMotion(torso, trust, feet, foot_trust, scale, fps, up, x@up-plane,vertical)


def smooth_gaps(signal, valid, sigma):
    """Only for finding extrema. Samples inside a gap have no fitting weight."""
    index = np.arange(len(signal))
    if not valid.any():
        return np.zeros_like(signal)
    fill = np.interp(index, index[valid], signal[valid])
    return gaussian_filter1d(fill, max(.5,sigma), mode='nearest')


def landing_cycles(obs, gaps, forbidden):
    """Find a visible fall and stop following an airborne apex, even in a chain of hops.

    Both the hips and shoulders must descend. A moving hand, a bend at the waist
    or an ordinary step alone cannot establish an impact. Allow a brief flight
    missed by the original contact detector when the shoe travels visibly.
    """
    fps = obs.fps
    n = len(gaps)
    valid = (obs.trust>.18).all(1)
    if np.sum(valid)<max(8, .35*fps):
        return []
    covered = valid.copy()
    for lo,hi in runs(~valid):
        if lo and hi<n and hi-lo<=max(1,round(.068*fps)):
            covered[lo:hi] = True
    down = -obs.up[:2]/length(obs.up[:2])
    torso = obs.torso@down
    y = np.column_stack([smooth_gaps(v,valid,.021*fps) for v in torso.T])
    middle = y.mean(1)
    scale = np.median(obs.scale)
    spacing = max(2, round(.21*fps))
    apex = find_peaks(-middle,distance=spacing,prominence=.032/scale)[0]
    bottoms = find_peaks(middle,distance=spacing,prominence=.025/scale)[0]
    result = []
    for low in bottoms:
        peaks = apex[(apex<low)&(apex>=low-round(.96*fps))]
        if not len(peaks):
            continue
        top = peaks[-1]
        if low-top < max(2,.07*fps):
            continue
        sl = slice(top,low+1)
        trust = valid[sl]
        if (not covered[sl].all() or trust.mean()<.76 or forbidden[sl].any()
                or (obs.height[sl,4]-obs.height[sl,1]).min()<.092
                or np.median(obs.height[sl,4]-obs.height[sl,1])<.135):
            continue
        fall = (y[low]-y[top])*np.median(obs.scale[sl])
        if fall.min()<.045 or fall.mean()<.075 or fall.mean()*fps/(low-top)<.36:
            continue
        if gaps[max(top,low-round(.07*fps)):low+1].min()>.026:
            continue
        near = slice(max(0,top-round(.064*fps)),min(n,top+round(.064*fps)+1))
        lifted = gaps[near].min(1).max()>.016
        if not lifted:
            # Near-ground IK can have erased the free interval. A toe must
            # actually move, both detectors must see it off the previous spot.
            lo = max(0,top-round(.13*fps))
            hi = min(n-1,top+round(.13*fps))
            moving = length(obs.feet[hi,:,1]-obs.feet[lo,:,1])*scale
            seen = (obs.foot_trust[[lo,hi],:,1]>.28).all(0)
            close = gaps[low]<.025
            if not (seen & close & (moving>.115)).any():
                continue
        result.append((int(top),int(low)))
    return result


def active_ranges(cycles, blocked, fps):
    """Keep unrelated motion, camera cuts and any other body contact unchanged."""
    active = np.zeros(len(blocked),bool)
    for top,low in cycles:
        lo = max(0,top-round(.34*fps))
        hi = min(len(active),low+round(.36*fps)+1)
        # Do not strand a partial contact at a clip boundary. A take can end
        # in the middle of the recovery step, or start just before takeoff.
        if lo<.18*fps:
            lo = 0
        if len(active)-hi<.18*fps:
            hi = len(active)
        before = np.flatnonzero(blocked[lo:top])
        after = np.flatnonzero(blocked[low:hi])
        if len(before):
            lo += before[-1]+1
        if len(after):
            hi = low + after[0]
        if top-lo>=max(2,.07*fps) and hi-low>=max(2,.065*fps):
            active[lo:hi] = True
    return active & ~blocked
