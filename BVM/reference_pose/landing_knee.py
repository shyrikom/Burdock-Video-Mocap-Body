"""Retain the bend side of a nearly extended SOMA knee in flight."""
import numpy as np
from .automatic_support import runs
from .landing_observations import length


def resolve_pole(hip, knee, ankle, hinge, allowed, fps):
    """Move only around the exact hip/ankle sphere intersection.

    Near extension the measured knee offset has a very short lever. A tiny
    noise spike can invert it. The local +Z hinge of each SOMA knee remains
    well defined at extension. Verify that axis against the adjacent bent
    poses and use it only in intervals with an actual direction mismatch.
    """
    direction = ankle-hip
    axis = direction/np.maximum(length(direction)[:,None],1.e-9)
    centre = hip+axis*((knee-hip)*axis).sum(1,keepdims=True)
    offset = knee-centre
    radius = length(offset)
    side = offset/np.maximum(radius[:,None],1.e-9)
    normal = np.cross(axis,hinge)
    scale = length(normal)
    normal /= np.maximum(scale[:,None],1.e-9)
    cosine = (normal*side).sum(1)
    bend = np.arctan2(radius,(axis*(knee-hip)).sum(1))
    bend += np.arctan2(radius,(axis*(ankle-knee)).sum(1))
    angle = np.rad2deg(bend)
    valid = (scale>.72)&allowed
    clear = valid & (angle>=15.) & (cosine>.86)
    result = knee.copy()
    for a,b in runs(valid & (angle<28.)):
        if not np.any((cosine[a:b]<.65)&(angle[a:b]<14.)):
            continue
        # A cut can begin or end in mid-air, so a one-sided confirmation
        # suffices there. Do not infer a bend in a wholly unobserved take.
        span = max(2,round(.21*fps))
        lo,hi = max(0,a-span),min(len(hip),b+span)
        stops = np.flatnonzero(~valid[lo:a])
        if len(stops):
            lo += stops[-1]+1
        stops = np.flatnonzero(~valid[b:hi])
        if len(stops):
            hi = b+stops[0]
        if not clear[lo:hi].any():
            continue
        # Reject discontinuous hinge axes (for example, a left/right swap).
        if ((normal[lo:hi-1]*normal[lo+1:hi]).sum(1)<.58).any():
            continue
        sl = slice(a,b)
        phi = np.arctan2((np.cross(normal[sl],side[sl])*axis[sl]).sum(1),cosine[sl])
        weight = np.clip((angle[sl]-10.)/18.,0.,1.)
        phi = (phi*weight**2*(3.-2.*weight))[:,None]
        radial = np.cos(phi)*normal[sl]+np.sin(phi)*np.cross(axis[sl],normal[sl])
        result[sl] = centre[sl]+radius[sl,None]*radial
    return result
