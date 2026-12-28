"""Repair an impulsive heel rise while retaining the world-space toe pivot."""
import numpy as np
from .automatic_support import runs
from .landing_observations import length
from .motion_path import log_rotation, exp_rotation, transpose


def heel_rise(world, state, active, protected, up, fps):
    """Fit the hindfoot about its fixed pivot, leaving landing and takeoff times intact."""
    turns = np.zeros((len(world),2,3))
    offset = np.zeros_like(turns)
    for side,ankle in enumerate((70,75)):
        foot = world[:,ankle]
        toes = world[:,ankle+1]
        for lo,hi in runs(state[:,side]==1):
            if (lo<2 or hi+1>=len(world) or hi-lo<3 or hi-lo>.27*fps
                    or state[lo-1,side]!=3 or state[hi,side]!=0
                    or not active[lo:hi].all() or protected[lo:hi].any()):
                continue
            if (length(toes[lo:hi,:3,3]-toes[lo,:3,3]).max()>.002
                    or length(log_rotation(toes[lo:hi,:3,:3]@toes[lo,:3,:3].T)).max()>.025):
                continue
            start = lo-2
            end = hi+2
            sample = foot[start:end,:3,:3]
            relative = log_rotation(sample@sample[1].T)
            if length(relative).max()>np.deg2rad(65):
                continue
            impulse = length(np.diff(relative,n=2,axis=0)).max()
            if impulse<np.deg2rad(max(6.,17.*30/fps)):
                continue
            # The foot initially rests flat. Use two immutable samples on
            # either side to match entry/exit velocity, not just end angles.
            d2 = np.diff(np.eye(len(sample)),n=2,axis=0)
            free = d2[:,2:-2]
            lam = (.68*fps/30.)**4
            delta = np.linalg.solve(np.eye(hi-lo)+lam*(free.T@free), -lam*free.T@d2@relative)
            updated = relative.copy()
            updated[2:-2] += delta
            changes = exp_rotation(updated)@sample[1]@transpose(sample)
            vec = log_rotation(changes[2:-2])
            # Bound the deformation at the skin crease even if the rigid
            # toe is stationary. Use one scale for the entire interval.
            vec *= min(1.,.12/max(.0001,float(length(vec).max())))
            v = toes[lo:hi,:3,3]-foot[lo:hi,:3,3]
            shift = v-(exp_rotation(vec)@v[...,None])[...,0]
            # The hindfoot cannot roll lower than the preceding flat stance.
            # Preserve the toe point. Only use that orientation if it is near.
            low = (foot[lo:hi,:3,3]+shift-foot[lo-1,:3,3])@up<0.
            if low.any():
                vec[low] = log_rotation(sample[1]@transpose(sample[2:-2][low]))
                if length(vec[low]).max()>.12:
                    continue
                shift = v-(exp_rotation(vec)@v[...,None])[...,0]
            new = foot[lo:hi,:3,3]+shift
            updated[2:-2] = log_rotation(exp_rotation(vec)@sample[2:-2]@sample[1].T)
            if (length(shift).max()>.028
                    or length(np.diff(updated,n=2,axis=0)).max()>.72*impulse
                    or np.min((new-foot[lo-1,:3,3])@up)<-.002):
                continue
            turns[lo:hi,side] = vec
            offset[lo:hi,side] = shift
    return turns,offset
