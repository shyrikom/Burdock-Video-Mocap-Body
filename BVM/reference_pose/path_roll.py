"""Avoid snapping the forefoot to its rest pose at a flat/heel boundary."""
import numpy as np

from reference_pose.automatic_support import runs
from reference_pose.contact import two_bone
from reference_pose.grip import set_world, world_fk
from reference_pose.motion_path import exp_rotation, log_rotation, transpose
from reference_pose.path_support import length


def roll_offsets(rotation, state, protected, fps):
    """Ease only the articulated side of a sudden change. Flat stays flat.

    Toe pivots, a knee hold or an earlier placement correction are boundaries,
    never donors for a heel roll. Keep the stronger of two overlapping ramps.
    """
    width = max(3, round(.085*fps))
    delta = np.zeros((len(state),3))
    weight = np.zeros(len(state))
    change = length(log_rotation(rotation[1:] @ transpose(rotation[:-1])))
    swap = (((state[:-1] == 2) & (state[1:] == 3)) |
            ((state[:-1] == 3) & (state[1:] == 2)))
    for i in np.flatnonzero(swap & (change > np.deg2rad(12.))):
        direction = 1 if state[i] == 3 else -1
        anchor = i if direction == 1 else i+1
        if protected[anchor]:
            continue
        for j in range(1, width):
            k = anchor+direction*j
            if not 0 <= k < len(state) or protected[k] or state[k] not in (0,2):
                break
            u = j/width
            w = 1.-u*u*(3.-2.*u)
            if w > weight[k]:
                delta[k] = w*log_rotation(rotation[anchor] @ rotation[k].T)
                weight[k] = w
    return delta


def motion_metrics(world, skin, ankle, normal, level):
    """Measure a shared contact band, never the distance between changing toes."""
    toe = world[:,ankle+1,:3,:3]
    angles = length(log_rotation(toe[1:] @ transpose(toe[:-1])))
    joints = world[:,ankle-1:ankle+1,:3,3]
    height = skin @ normal-level
    low = height.min(1)
    active = (height < low[:,None]+.006) & (low[:,None]<.010)
    shared = active[1:] & active[:-1]
    slide = (np.diff(skin,axis=0)*shared[...,None]).sum(1)
    slide /= np.maximum(shared.sum(1),1)[:,None]
    distance = length(slide-(slide @ normal)[:,None]*normal)*1000.
    measures = np.array([np.degrees(angles).max(),length(np.diff(joints,n=2,axis=0)).max()*1000.,
                         length(np.diff(joints[:,0],axis=0)).max()*1000.,
                         distance.max(),distance.sum()])
    # A pair with no common point is unobservable, not a measured zero slip.
    return measures,shared.any(axis=1)


def roll_improves(before, after, observed, retained):
    # The window includes two frames at each end. A better toe angle alone
    # must not justify a new knee snap or a foot skating across the ground.
    return (observed.any() and not (observed & ~retained).any()
            and after[0]<before[0]*.94 and after[1]<=1.04*before[1]+1.
            and after[2]<=before[2]+1.5 and after[3]<=before[3]+1.2
            and after[4]<=before[4]+2.)


def ease_rolls(poses, world, surface, support, native, fps, blocked, decode):
    """Correct forefoot rotations, keeping the ankle's in-plane path verbatim.

    Decode the new sole first to measure the vertical compensation required.
    Apply it with two-bone IK and measure again on the deformed surface. The
    caller re-decodes the full result after all accepted windows.
    """
    normal, level = support['ground_normal'],support['ground_offset']
    changed = np.zeros_like(blocked,dtype=bool)
    log = []
    for side,ankle in enumerate((70,75)):
        state = support['state'][:,side]
        sole = support[('sole_left','sole_right')[side]]
        delta = roll_offsets(poses[:,ankle],state,blocked[:,side],fps)
        gap = (surface[:,sole] @ normal - level).min(1)
        for lo,hi in runs(length(delta)>1.e-6):
            ids = np.arange(lo,hi)
            hold = state[ids]==2
            if not hold.any() or np.any(np.abs(gap[ids[hold]])>.010):
                continue
            window = slice(max(0,lo-2),min(len(world),hi+2))
            if window.stop-window.start < 3:
                continue
            ref = world[window]
            pad = surface[window][:,sole]
            before,observed = motion_metrics(ref,pad,ankle,normal,level)
            if not observed.any():
                continue
            for amount in (1.,.60):
                pose = poses[ids].copy()
                pose[:,ankle] = exp_rotation(delta[ids]*amount) @ pose[:,ankle]
                trial = decode(ids,pose)[0][:,sole]
                offset = gap[ids]-(trial @ normal-level).min(1)
                if np.max(np.abs(offset))>.027:
                    continue
                target = world[ids,ankle,:3,3] + offset[:,None]*normal
                for k,i in enumerate(ids):
                    old = world[i]
                    a,b = ankle-2,ankle-1
                    top,bottom,_,_,_ = two_bone(*old[[a,b,ankle],:3,3],target[k],
                                                 old[a,:3,:3],old[b,:3,:3])
                    # FK orientation is independent of the common translation.
                    for j,r in ((a,top),(b,bottom),(ankle,old[ankle,:3,:3])):
                        set_world(pose[k],world_fk(pose[k],np.zeros(3),native),j,r,native)
                vertices,_,fitted = decode(ids,pose)
                height = (vertices[:,sole] @ normal-level).min(1)
                if (length(fitted[:,ankle,:3,3]-target).max()>.000045
                        or np.abs(height-gap[ids]).max()>.001
                        or np.min(height)<-.00020 or np.max(height[hold])>.008):
                    continue
                test,foot = ref.copy(),pad.copy()
                test[ids-window.start] = fitted
                foot[ids-window.start] = vertices[:,sole]
                after,retained = motion_metrics(test,foot,ankle,normal,level)
                if roll_improves(before,after,observed,retained):
                    changed[ids,side] = True
                    poses[ids,ankle-3:ankle+1] = pose[:,ankle-3:ankle+1]
                    log.append(dict(side='lr'[side],start=int(lo),end=int(hi-1),
                                    before=np.round(before,3).tolist(),after=np.round(after,3).tolist(),
                                    height_mm=round(float(abs(offset).max())*1000.,3)))
                    break
    return changed,log
