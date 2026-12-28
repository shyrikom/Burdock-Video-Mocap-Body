"""Keep a kneeling contact while the heel rotates about a stationary forefoot."""
import numpy as np
from scipy import sparse

from reference_pose.motion_path import Equations, blocks, differences
from reference_pose.path_support import length


def settle_pelvis(hip, target, thigh, mask, fps):
    """Let the trunk follow the fixed knee without changing thigh length.

    Smooth the world motion, rather than just the correction. A discontinuity
    in an earlier framewise contact estimate must not survive this step.
    """
    rate = 30./fps
    count = len(hip)
    delta = np.zeros_like(hip)
    free = np.repeat(mask,3)
    matrix = sparse.eye(3*count,format='csr')
    d2,d3 = (differences(count,3,i) for i in (2,3))
    # Leave a short transition to and from unconstrained frames.
    transition = max(3,round(.16*fps))
    active = mask.copy()
    for _ in range(transition):
        active |= np.r_[False,active[:-1]] | np.r_[active[1:],False]
    for _ in range(5):
        pos = hip+delta
        reach = pos[mask]-target
        distance = length(reach)
        axis = reach/np.maximum(1.e-6,distance[:,None])
        eq = Equations(3*count)
        eq.add(distance-thigh[mask],blocks(axis[:,None,:])@matrix[free],.001)
        eq.add(delta,matrix,[.024,.045,.025])
        eq.add(np.diff(delta,axis=0),differences(count,3,1),.013*rate)
        eq.add(np.diff(pos,axis=0,n=2),d2,.005*rate**2)
        eq.add(np.diff(pos,axis=0,n=3),d3,.003*rate**3)
        delta += eq.step(np.repeat(active,3),1.)
    return delta


def edge_support(frames,state,gaps,blocked,fps):
    """A clip can end during contact, with no visible release on the far side.

    Require an approach to a measured low skin patch, a forefoot, and the
    opposite flat foot. Visibility, stationarity, reach and plane intersection
    are checked separately before any changes are made.
    """
    if not 12<=fps<=125:
        return []
    duration=max(3,round(.10*fps))
    look=max(3,round(.12*fps))
    if len(frames)<2*(duration+look):
        return []
    items=[]
    for order in (np.arange(len(frames)),np.arange(len(frames))[::-1]):
        span=order[-(duration+look):]
        active=span[-duration:]
        if blocked[span].any():
            continue
        for side in range(2):
            if ((state[active,side]!=1).any() or (state[active,1-side]!=3).any()
                    or not np.isfinite(gaps[span,side]).all()):
                continue
            low=gaps[active,side]
            if (low.min()<-.012 or low.max()>.016 or low[-1]>.008 or low[-2]>.010
                    or gaps[span[0],side]<.05 or np.diff(gaps[span,side]).max()>.006):
                continue
            items.append(dict(start=int(frames[active.min()]),end=int(frames[active.max()]),
                              side='lr'[side],at_edge=True))
    return items


def missing_edge_track(agree, primary, confidence, other, scale, toe, opposite, fps, minimum):
    """Validate a short dropout at one end of an otherwise observed kneel."""
    k = np.flatnonzero(agree)
    gap = len(agree)-len(k)
    if (len(k)<minimum or gap<1 or gap>.08*fps or len(k)<.72*len(agree)
            or (k[0]!=0 and k[-1]!=len(agree)-1) or np.any(np.diff(k)!=1)):
        return False
    # Only absent samples may be bridged. Disagreement, an unplanted toe,
    # movement of the opposite foot or visible knee travel all veto the hold.
    return bool(np.all(other[~agree,2]==0.) and np.all(confidence>3.2)
                and np.all(opposite==3) and np.isfinite(primary).all()
                and length(primary-np.median(primary,axis=0)).max()*np.median(scale)<.015
                and length(np.ptp(toe,axis=0))<.003)


def knee_hold(x, frames, xy, scores, secondary, state, up, floor, gaps, candidates,
              occupied, focal, center, fps):
    """Validate the visible knee, independently of the earlier IK outcome.

    A rejected vertical solve can still contain a sound contact observation.
    Require a corroborated stationary knee, a truly anchored toe and enough
    reach to move the heel. Sliding knees and two-knee supports stay untouched.
    """
    shift = np.zeros_like(x[:,1])
    targets = np.zeros((len(x),2,3))
    locks = np.zeros((len(x),2),bool)
    if not candidates or xy is None or secondary is None or len(x)<7:
        return shift,targets,locks
    for item in candidates:
        side = 'lr'.index(item['side'][0])
        mask = (frames>=item['start']) & (frames<=item['end'])
        k = np.flatnonzero(mask)
        edge=item.get('at_edge',False)
        minimum=max(3,round(.10*fps)) if edge else max(5,round(.15*fps))
        if len(k)<minimum or (state[k,side]!=1).any():
            continue
        if (np.any(gaps[k,1-side]<.035) or np.max(np.abs(gaps[k,side]))>.060
                or np.any(occupied[k]) or np.any(locks[k])):
            continue
        a = 68+side*5
        hip,knee,ankle,toe = np.moveaxis(x[:,a:a+4],1,0)
        if length(np.ptp(toe[k],axis=0))>.007:
            continue
        primary = xy[k,13+side]
        other = secondary[k,11+side]
        scale = knee[k,2]/focal
        agree = ((scores[k,13+side]>3.2) & (other[:,2]>.48)
                 & (length(other[:,:2]-primary)*scale<(.065 if edge else .055)))
        if agree.sum()<.84*len(k) and (edge or not missing_edge_track(
                agree,primary,scores[k,13+side],other,scale,toe[k],state[k,1-side],fps,minimum)):
            continue
        rays = (.65*primary+.35*other[:,:2])[agree]
        ray = np.median(rays,axis=0)
        if np.max(length(rays-ray))*np.median(scale)>.022:
            continue
        # With a single camera, use the image for lateral placement and
        # the median shin position for depth. Skin, not joint Y, sets height.
        radius = np.median(knee[k]@up-floor-gaps[k,side])
        point = np.median(knee[k],axis=0)
        point[:2] = (ray-center)*(point[2]/focal)
        point += up*(floor+radius+.004-point@up)
        if edge:
            # A truncated interval cannot supply reliable median depth.
            # Intersect the observed stationary knee ray with the surface
            # at its measured radius. Exclude grazing and inconsistent rays.
            direction=np.r_[(ray-center)/focal,1.]
            denom=direction@up
            if not np.isfinite(denom) or denom>-.10:
                continue
            position=direction*((floor+radius+.004)/denom)
            if position[2]<.5 or abs(position[2]-point[2])>.12:
                continue
            point=position
        shin = length(knee[k]-ankle[k])
        heel = length(ankle[k]-toe[k])
        span = length(toe[k]-point)
        if (not .012<radius<.105 or length(knee[k]-point).max()>.17
                or np.any(span>shin+heel-.008) or np.any(span<np.abs(shin-heel)+.008)):
            continue
        rim = max(3,round(.16*fps))+3
        region = slice(max(0,k[0]-rim),min(len(x),k[-1]+rim+1))
        delta = settle_pelvis(hip[region],point,length(hip[region]-knee[region]),
                              mask[region],fps)
        active = length(delta)>0.
        if (np.any(occupied[region][active]) or np.any(shift[region][active])
                or length(delta).max()>.061 or length(np.diff(delta,axis=0)).max()>.036*30./fps):
            continue
        # A second support cannot be sacrificed to seat the first knee.
        other_leg = x[region,68+5*(1-side):71+5*(1-side)]
        max_reach = length(np.diff(other_leg,axis=1)).sum(1)
        needed = length(other_leg[:,0]+delta-other_leg[:,2])
        if np.any((needed>max_reach-.001) & (state[region,1-side]>0) & active):
            continue
        shift[region] += delta
        locks[k,side] = True
        targets[k,side] = point
    return shift,targets,locks
