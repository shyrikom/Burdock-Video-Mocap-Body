"""Surface-aware wrist and digit trajectories for inversions and low holds."""

import numpy as np
from reference_pose.automatic_support import runs
from reference_pose.contact import normalize, between
from reference_pose.grip import set_world, world_fk
from reference_pose.motion_path import exp_rotation, log_rotation, transpose
from reference_pose.path_support import length


def hand_vertices(weights, names, side):
    label = ('LeftHand','RightHand')[side]
    cols = [k for k,name in enumerate(names) if name.startswith(label)]
    return np.flatnonzero(weights[:,cols].sum(1)>.68)


def tangent(x, up):
    return x-up*(x@up)


def open_pose(pose, translation, native, side, forward, up):
    """Orient the bind palm and spread the unloaded, curled digits to bear weight."""
    wrist = (15,43)[side]
    sign = (1.,-1.)[side]
    across = np.cross(forward,up)*sign
    rest = world_fk(np.broadcast_to(np.eye(3),pose.shape),np.zeros(3),native)
    r = np.stack((forward*sign,up,across),axis=1)@rest[wrist,:3,:3]
    p = pose.copy()
    p[wrist:wrist+24] = np.eye(3)
    set_world(p,world_fk(p,translation,native),wrist,r,native)
    # Distribute extension along the metacarpals. Keep the proximal thumb
    # abducted rather than driving its pad through the lower palm.
    size = length(rest[wrist+14,:3,3]-rest[wrist,:3,3])/.162
    for root, spread, slope, end_angle in ((1,.70,.021,.12),(5,.19,.022,.13),
                                            (10,0.,.021,.13),(15,-.13,.023,.13),(20,-.27,.025,.14)):
        count = 3 if root==1 else 4
        direction = normalize(forward+across*spread)
        for k in range(count):
            j = wrist+root+k
            w = world_fk(p,translation,native)
            bone = w[j+1,:3,3]-w[j,:3,3]
            if k==0:
                axis = normalize(tangent(bone,up))
                if root==1:
                    axis = normalize(.30*axis+.70*direction)
                dz = (w[wrist,:3,3]-w[j,:3,3])@up-slope*size
                along = np.sqrt(max(0.,bone@bone-dz*dz))
                goal = axis*along+up*dz
            else:
                goal = direction-end_angle*up
            set_world(p,w,j,between(bone,goal)@w[j,:3,:3],native)
    return p,r


def palm_intervals(x, wrist, hand_height, xy, scores, side, up, level, fps, missing):
    """A single hand under the inverted trunk, visible and still on the mat."""
    wr = x[:,wrist]
    shoulder = x[:,wrist-2]
    height = wr@up-level
    pixels = xy[:,9+side]
    stationary = length(np.diff(pixels,axis=0)) * fps
    torso = np.maximum(35.,length(xy[:,5:7].mean(1)-xy[:,11:13].mean(1)))
    speed = np.minimum(np.r_[np.inf,stationary],np.r_[stationary,np.inf])
    mask = (((x[:,1]-x[:,4])@up>.025) & ((shoulder-wr)@up > .26)
            & (height < .16) & (hand_height < .032) & (hand_height > -.18)
            & (scores[:,9+side] > 3.2) & ~missing & (speed < 2.0*torso))
    mask[1:-1] |= mask[:-2] & mask[2:] & ~missing[1:-1]
    for lo, hi in runs(mask):
        if hi-lo<max(4,round(fps*.155)) or hand_height[lo:hi].min()>-.012:
            continue
        anchor = np.median(pixels[lo:hi],axis=0)
        if np.quantile(length(pixels[lo:hi]-anchor),.85) > .15*np.median(torso[lo:hi]):
            continue
        yield lo,hi,anchor


def palm_forward(x, wrist, xy, scores, side, lo, hi, fps, up):
    # A foreshortened fingertip at touchdown can be assigned to the wrist.
    # Inspect both approach and release before choosing palm azimuth.
    radius = max(2,round(fps*.105))
    ids = np.arange(max(lo-radius,0), min(len(x),hi+radius))
    tips = (91 if side==0 else 112)+np.array([8,12,16,20])
    delta = np.median(xy[ids][:,tips],axis=1)-xy[ids,9+side]
    valid = np.median(scores[ids][:,tips],axis=1)>3.4
    near = (abs(delta[:,1]) < 1.5*np.abs(delta[:,0]))
    clear = valid & near & (np.abs(delta[:,0])>4.)
    if clear.sum() < 2:
        return None
    direction = np.sign(delta[clear,0]).mean()
    if abs(direction) < .51:
        return None
    across = np.median(x[lo:hi,wrist+6]-x[lo:hi,wrist+21],axis=0)
    yaw = tangent(np.cross(up,across)*(1. if side==0 else -1.),up)
    forward = tangent([np.sign(direction),0.,0.],up)
    if length(yaw)>.01 and yaw@forward > 0.:
        forward = .72*forward+.28*normalize(yaw)
    return normalize(forward)


def planted_center(shoulders, wrists, up, level, radius, screen_x):
    """Choose a single reachable point in depth, independent of frame order."""
    lower = min(wrists[:,2].min(),shoulders[:,2].min())-.10
    upper = max(wrists[:,2].max(),shoulders[:,2].max())+.10
    z = np.linspace(lower,upper,321)
    y = (level-(up[0]*screen_x+up[2])*z)/up[1]
    candidates = np.column_stack((z*screen_x,y,z))
    excess = length(shoulders[:,None]-candidates[None])-radius
    cost = np.maximum(0.,excess+.003).max(0)**2
    cost += .0004*np.mean((wrists[:,None,2]-z)**2,axis=0)
    return candidates[cost.argmin()]


def smoothstep(t):
    x = np.clip(t,0.,1.)
    return x**3*(10.-15.*x+6.*x*x)


def low_intervals(x,wrist,gap,xy,scores,side,up,level,fps,missing,state,focal):
    """A still, low hand next to planted feet, distinct from a passing swing.

    Require the digit track as well as the wrist and the original hand
    surface. A compact set of curled fingers must not be spread to stand on.
    """
    base=91+21*side
    tips=base+np.array([8,12,16,20])
    knuckles=tips-3
    scale=x[:,wrist,2]/focal
    h=x[:,wrist]@up-level
    shoulder=x[:,wrist-2]@up-level
    distal=np.median(xy[:,tips],axis=1)
    mark=xy[:,9+side]
    good=((gap<.032)&(gap>-.05)&(h<.167)&(h>.034)&
          (((x[:,4]-x[:,1])@up)>.025)&(shoulder-h>.30)&
          (scores[:,9+side]>3.)&(np.median(scores[:,tips],axis=1)>3.3)&~missing)
    for a,b in runs(good):
        if b-a<max(6,round(.24*fps)) or gap[a:b].min()>.003:
            continue
        if (state[a:b]>0).any(1).mean()<.60:
            continue
        span=np.arange(a,b)
        ref=np.median(distal[span],axis=0)
        variation=length(distal[span]-ref)*scale[span]
        still=variation<.023
        if still.mean()<.65:
            continue
        parts=list(runs(still))
        lo,hi=max(parts,key=lambda r:r[1]-r[0])
        lo,hi=int(a+lo),int(a+hi)
        if hi-lo<max(5,round(.18*fps)):
            continue
        anchor=np.median(mark[lo:hi],axis=0)
        if np.median(length(mark[lo:hi]-anchor)*scale[lo:hi])>.028:
            continue
        reach=length(xy[lo:hi,tips]-xy[lo:hi,knuckles])*scale[lo:hi,None]
        kind='inclined' if np.median(reach)>.043 else 'closed'
        yield lo,hi,anchor,kind


def approach_position(wrist, anchor, free, shift):
    """Blend in the corrected camera space, then return an unshifted IK goal.

    The translation is applied after FK. At each boundary the fixed fraction
    of a wrist must not inherit the pelvis correction a second time.
    """
    return anchor + free*(wrist-anchor) - (1.-free)*shift


def release_mask(keys, full, stop, distance, gap, fps):
    """End the optional finger roll when the original skin is lifting clear.

    The observed flat support is never shortened. A static offset or a
    single noisy positive gap is insufficient to detach a hand.
    """
    release=(keys>=stop)&(distance<=max(1,round(.095*fps)))
    for k in keys[release]:
        if (0<k<len(gap)-1 and gap[k]>.028 and
                (gap[k]-gap[k-1])*fps>.45 and (gap[k+1]-gap[k])*fps>.25):
            release[keys>=k]=False
            break
    return full | release


def open_intervals(world, poses, translation, native, side, mesh, ids, support,
                   xy, scores, missing, focal, center, fps, evaluate, shift=None):
    """Create a rigid wrist path and a calibrated finger pose before arm IK."""
    up, level = support['ground_normal'],float(support['ground_offset'])
    wrist = (15,43)[side]
    x = world[...,:3,3]
    if shift is None:
        shift = np.zeros_like(x[:,wrist])
    mask = np.zeros(len(x),bool)
    hard = np.zeros(len(x),bool)
    goal = x[:,wrist].copy()
    rotation = world[:,wrist,:3,:3].copy()
    gap = (mesh[:,ids]@up).min(1)-level
    intervals = []
    if xy is None or abs(up[1])<.60 or xy.shape[1]<133:
        return mask,hard,goal,rotation,intervals
    arm = x[:,wrist-2:wrist+1]
    reach = length(np.diff(arm[0],axis=0)).sum()
    candidates=[(*span,'flat') for span in palm_intervals(x,wrist,gap,xy,scores,side,up,level,fps,missing)]
    candidates.extend(low_intervals(x,wrist,gap,xy,scores,side,up,level,fps,missing,support['state'],focal))
    for lo,hi,anchor,kind in candidates:
        forward = palm_forward(x,wrist,xy,scores,side,lo,hi,fps,up)
        if forward is None and kind!='closed':
            continue
        i = (lo+hi)//2
        if kind=='closed':
            sample,r=poses[i].copy(),rotation[i].copy()
        else:
            sample,r = open_pose(poses[i],translation[i],native,side,forward,up)
            if kind=='inclined':
                r=exp_rotation(np.cross(up,forward)*np.deg2rad(28.))@r
                set_world(sample,world[i],wrist,r,native)
        sample_mesh,_,sample_world = evaluate(sample[None],translation[i:i+1])
        floor_offset = .002-((sample_mesh[0,ids]-sample_world[0,wrist,:3,3])@up).min()
        axis = (anchor[0]-center[0])/focal
        radius = reach if kind=='flat' else reach-.012
        core = np.flatnonzero(((arm[lo:hi,0]@up-level)-floor_offset < radius-.001)
                              & (arm[lo:hi,2]@up-level<(.118 if kind=='flat' else .165))) + lo
        if len(core)<max(4,round(fps*.135)):
            continue
        start,stop = int(core[0]),int(core[-1]+1)
        goal_w = planted_center(arm[start:stop,0],arm[start:stop,2],up,level+floor_offset,radius,axis)
        if kind!='flat':
            while stop-start>=max(5,round(.16*fps)):
                distances=length(arm[start:stop,0]-goal_w)
                if distances.max()<radius and length(goal_w-arm[start:stop,2]).max()<.15:
                    break
                if distances[0]>distances[-1]:
                    start+=1
                else:
                    stop-=1
                goal_w=planted_center(arm[start:stop,0],arm[start:stop,2],up,level+floor_offset,radius,axis)
            if stop-start<max(5,round(.16*fps)):
                continue
        if (length(arm[start:stop,0]-goal_w).max()>reach+.002 or
                length(goal_w-arm[start:stop,2]).max()>.245 or
                length(goal_w[:2]/goal_w[2]*focal+center-anchor)>.014*focal):
            continue
        width = max(4,round(.19*fps))
        # Curling immediately after a flat or inclined support produces a
        # large fingertip kick even when the wrist itself is smooth. Keep
        # the pads extended through release, then ease back independently.
        digit_width = max(width,round(.32*fps)) if kind!='closed' else width
        keys = np.arange(max(0,start-digit_width+1),min(len(x),stop+digit_width-1))
        if mask[keys].any() or missing[keys].any():
            continue
        full = (keys>=start)&(keys<stop)
        distance = np.maximum(0,np.maximum(start-keys,keys-stop+1))
        amount = smoothstep(1.-distance/width)[:,None,None]
        before = rotation[keys]
        turns = exp_rotation(amount[:,:,0]*log_rotation(r@transpose(before)))@before
        # Open the fingers earlier and retain extension when the palm lifts.
        digits = slice(wrist,wrist+24)
        base = poses[keys,digits]
        delay = round(.085*fps) if kind!='closed' else 2
        opening = smoothstep((digit_width-distance)/max(1,digit_width-delay))[:,None,None]
        new = exp_rotation(opening*log_rotation(sample[digits]@transpose(base)))@base
        poses[keys,digits] = new
        core = distance<width
        keys,full,distance,amount,turns,new = (a[core] for a in (keys,full,distance,amount,turns,new))
        trial = poses[keys].copy()
        trial[:,digits] = new
        for row,k in enumerate(keys):
            set_world(trial[row],world[k],wrist,turns[row],native)
        trial_skin,_,trial_world = evaluate(trial,translation[keys])
        local = trial_skin[:,ids]-trial_world[:,wrist,None,:3,3]
        low = (local@up).min(1)
        # Let the palm rotate about the finger pads during release. Only
        # the final fraction of the entry and exit are allowed to touch.
        progress = 1.-amount[:,0,:]
        position = approach_position(x[keys,wrist],goal_w,progress,shift[keys])
        floor = level - shift[keys]@up
        need = floor+.002-low-position@up
        touching = full if kind=='closed' else release_mask(keys,full,stop,distance,gap,fps)
        need = np.where(touching,need,np.maximum(0.,need))
        position += need[:,None]*up
        # As the shoulder rises, a flat hand becomes unreachable before
        # the fingertips leave the floor. Roll about the transverse palm
        # axis and solve the contact height of the lowest actual pad.
        axis_roll = np.cross(up,forward) if forward is not None else None
        for j in np.flatnonzero(touching & ~full):
            shoulder = arm[keys[j],0]
            transverse = length(tangent(position[j]-shoulder,up))
            height = shoulder@up-floor[j]-np.sqrt(max(0.,(reach-.003)**2-transverse**2))
            if height <= position[j]@up-floor[j]:
                continue
            lo_rot,hi_rot = 0.,np.deg2rad(28.)
            for _ in range(14):
                angle = .5*(lo_rot+hi_rot)
                lowest = (local[j]@(exp_rotation(axis_roll*angle).T@up)).min()
                if .002-lowest < height:
                    lo_rot = angle
                else:
                    hi_rot = angle
            change = exp_rotation(axis_roll*hi_rot)
            turns[j] = change@turns[j]
            position[j] += up*(floor[j]+.002-(local[j]@(change.T@up)).min()-position[j]@up)
        far = length(position-arm[keys,0]) > reach-.001
        for j in np.flatnonzero(far & ~full):
            offset = position[j]-arm[keys[j],0]
            rise = max(0.,-offset@up)
            if rise > reach-.004:
                position[j] += up*(rise-reach+.004)
            limit = np.sqrt(max(0.,(reach-.001)**2-(offset@up+max(0.,rise-reach+.004))**2))
            radial = tangent(offset,up)
            position[j] -= radial*max(0.,1.-limit/max(length(radial),1.e-7))
        mask[keys] = True
        hard[keys[touching]] = True
        goal[keys] = position
        rotation[keys] = turns
        # The blend-in and blend-out replace prior contact classifications
        # too. They may move freely even while the hand is close to the floor.
        interval=dict(side=('left','right')[side],start=start,end=stop-1,kind=kind,
                      transition_start=int(keys[0]),transition_end=int(keys[-1]))
        after=keys[touching & ~full]
        if len(after):
            interval['release_end']=int(after[-1])
        intervals.append(interval)
    return mask,hard,goal,rotation,intervals
