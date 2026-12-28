"""Borrow depth from a matching swing only when a missing arm is occluded."""
import numpy as np
from .arm_visibility import ARM_CHAINS,torso_occlusion
from .automatic_support import runs
from .landing_observations import length
from .limb_depth import project
from .motion_path import exp_rotation,log_rotation,transpose


def repeated_swing(x, points, trust, mesh, faces, unavailable, focal, center, fps):
    """Find a matching motion either earlier or later in the same capture.

    The obscure arm is excluded from the body match. Require the same visible
    trajectory of the other hand, agreement on the two sides of the gap, and
    an actual change from visible to occluded on the reconstructed torso.
    """
    if (points is None or trust is None or not 12<=fps<=125 or len(x)<fps
            or not focal>0 or not np.isfinite(trust).all()):
        return []
    found = []
    n = len(x)
    pad = max(2,round(.066*fps))
    context = max(3,round(.15*fps))
    for side,(shoulder,elbow,wrist) in enumerate(ARM_CHAINS):
        other = 1-side
        if not (trust[:,side,1]<.30).any():
            continue
        opposite = ARM_CHAINS[other][-1]
        pose = x[:,[4,13,41,68,69,70,73,74,75,opposite-1,opposite]]-x[:,1:2]
        local = x[:,elbow:wrist+1]-x[:,shoulder:shoulder+1]
        span = float(np.median(length(local[:,0])+length(local[:,0]-local[:,1])))
        if not .23<span<1.10:
            continue
        for a,b in runs(trust[:,side,1]<.30):
            if (a<context or b+context>n or not .11*fps<=b-a<=.51*fps
                    or unavailable[a-context:b+context].any()
                    or (trust[a:b,side,0]>.75).any()
                    or np.mean(trust[a:b,other,1]>.7)<.72):
                continue
            # Only the return of a rapid rear swing is ambiguous here.
            other_wrist = x[a:b,opposite]-x[a:b,opposite-2]
            if other_wrist[:,2].max()<.30*span or np.ptp(other_wrist[:,2])<.12*span:
                continue
            mid = (a+b)//2
            distances = np.sqrt((length(pose-pose[mid])**2).mean(1))
            offsets = np.flatnonzero(distances<.18*span)-mid
            offsets = offsets[(np.abs(offsets)>.7*fps)&(a+offsets>=context)&(b+offsets+context<=n)]
            if not len(offsets):
                continue
            # Limit search memory on long uncut takes with a repeated action.
            ids = np.arange(a-pad,b+pad)
            costs = []
            for j in offsets[np.argsort(distances[mid+offsets])[:64]]:
                if unavailable[a+j-context:b+j+context].any():
                    continue
                error = length(pose[ids+j]-pose[ids])
                cost = np.sqrt(np.mean(error**2))/span
                if cost<.125:
                    costs.append((cost,j))
            if not costs:
                continue
            cost,j = min(costs)
            use = np.arange(a,b)
            shoulder_depth = local[use+j,0,2]-local[use,0,2]
            if ((shoulder_depth>.40*span).mean()<.34 or
                    np.mean(trust[use+j,side,1]>.45)<.24 or
                    np.mean(trust[use+j,other,1]>.70)<.70):
                continue
            edges = []
            for candidates in (np.arange(a-1,a-context-1,-1),np.arange(b,b+context)):
                good = ((trust[candidates,side,1]>.72)&(trust[candidates+j,side,1]>.72)&
                        (length(local[candidates]-local[candidates+j]).max(1)<.22*span))
                if not good.any():
                    break
                edges.append(candidates[good][0])
            if len(edges)!=2:
                continue
            # A guessed continuation must have a measurable boundary at both
            # ends in this take. Never borrow a distant wrist as its endpoint.
            anchor = x[edges,wrist]
            error = length(project(anchor,focal,center)-points[edges,side,1])*anchor[:,2]/focal
            if not np.isfinite(error).all() or (error>.15*span).any():
                continue
            current = x[use,elbow:wrist+1]
            proposal = local[use+j]+x[use,shoulder:shoulder+1]
            blocked,_ = torso_occlusion(np.concatenate((current,proposal),1),mesh[use],faces,focal)
            evidence = blocked[:,2:].any(1)&~blocked[:,:2].any(1)
            if evidence.sum()<max(3,.35*(b-a)):
                continue
            found.append(dict(side=side,start=int(a),end=int(b-1),offset=int(j),
                              before=int(edges[0]),after=int(edges[1]),score=float(cost)))
    return found


def seed_repeated_swing(path,segments,side,trust):
    """Keep both visible ends. Refit angles and the observed image rays afterwards."""
    for event in segments:
        if event['side']!=side:
            continue
        j = event['offset']
        lo,hi = event['before'],event['after']
        ii = np.arange(lo+1,hi)
        if not len(ii):
            continue
        rise = np.clip((ii-lo)/max(1,event['start']-lo),0.,1.)
        fall = np.clip((hi-ii)/max(1,hi-event['end']),0.,1.)
        blend = np.minimum(rise,fall)
        blend = blend*blend*(3.-2.*blend)
        earlier = path.initial[ii]
        diff = log_rotation(path.initial[ii+j]@transpose(earlier))
        new = exp_rotation(diff*blend[:,None,None])@earlier
        path.initial[ii] = new
        # Keep the current shoulder and bone lengths. A confident point at
        # reappearance supplies its own screen position, regardless of depth.
        coords = path.positions(path.initial)[ii]
        rays = path.target[ii,:,:2]/path.target[ii,:,2:]
        keep = np.clip((trust[ii]-.48)/.29,0.,1.)
        coords[:,:2,:2] += keep[...,None]*(rays[:,:2]*coords[:,:2,2:]-coords[:,:2,:2])
        path.target[ii] = coords


def check_swing(events, old, new, points, trust, mesh, faces, focal, center, fps):
    """Test actual skin occlusion and both joins after solving all joints."""
    margins = max(2,round(.10*fps))
    for event in events:
        side = event['side']
        shoulder,elbow,wrist = ARM_CHAINS[side]
        gap = slice(event['start'],event['end']+1)
        affected = slice(max(0,event['before']-margins),event['after']+1+margins)
        arm = slice(elbow,wrist+1)
        blocked,_ = torso_occlusion(new[gap,arm],mesh[gap],faces,focal)
        if blocked.any(1).sum()<max(2,.30*len(blocked)):
            return 'swing_visibility'
        visible = trust[affected,side]>.72
        xy = points[affected,side]
        residuals = []
        accel = []
        for x in (old,new):
            joints = x[affected,arm]
            error = length(project(joints,focal,center)-xy)*joints[...,2]/focal
            residuals.append(error[visible])
            local = joints-x[affected,shoulder:shoulder+1]
            accel.append(length(np.diff(local,n=2,axis=0)).max(0))
        change = residuals[1]-residuals[0]
        if not np.isfinite(change).all() or (change>.030).any():
            return 'swing_reappearance'
        if (accel[1]>1.12*accel[0]+.009*(30./fps)**2).any():
            return 'swing_join'
    return None
