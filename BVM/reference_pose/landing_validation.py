"""Independent checks on decoded flight, stance and compression before replacing a take."""
import json
import numpy as np
from .automatic_support import runs
from .landing_observations import length
from .limb_depth import project
from .motion_path import log_rotation, transpose


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if np.size(values) else 0.


def profile(obs, world, focal, center, cycles, active):
    """Displacement and timing in the video, with no absolute body-proportion bias."""
    x = world[...,:3,3]
    vertical = -obs.up[:2]/length(obs.up[:2])
    trace = project(x[:,[68,73,13,41]],focal,center).mean(1)@vertical
    seen = obs.torso.mean(1)@vertical
    k = max(1,round(.069*obs.fps))
    valid = active & (obs.trust>.18).all(1)
    travel = valid[k:] & valid[:-k]
    observed = (seen[k:]-seen[:-k])*obs.scale[k:]
    error = (trace[k:]-trace[:-k])-(seen[k:]-seen[:-k])
    error *= obs.scale[k:]
    amplitude = []
    for a,b in cycles:
        amplitude.append([(seen[b]-seen[a])*obs.scale[a],(trace[b]-trace[a])*obs.scale[a]])
    ref,fit = np.asarray(amplitude).T
    # The relative limb trajectory is independent of the true impact of the
    # whole body. Measure it separately from absolute changes in root speed.
    bend = x[:,[69,74]]-x[:,[68,73]]
    lower = x[:,[70,75]]-x[:,[69,74]]
    c = np.sum(bend*lower,-1)/(length(bend)*length(lower))
    angles = np.rad2deg(np.arccos(np.clip(c,-1.,1.)))
    accel = np.abs(np.diff(angles,axis=0,n=2))
    legs = x[:,[69,70,74,75]]-x[:,1:2]
    snap = length(np.diff(legs,axis=0,n=3))*1000.
    foot = world[:,[70,75],:3,:3]
    turn = np.rad2deg(log_rotation(foot[1:]@transpose(foot[:-1])))
    return dict(travel_error_mm=rms(error[travel])*1000.,
                travel_mm=rms(observed[travel])*1000.,
                fall_error_mm=rms(fit-ref)*1000.,fall_mm=(fit*1000).round(2).tolist(),
                observed_fall_mm=(ref*1000).round(2).tolist(),
                knee_change_deg=float(accel.max()),knee_rms_deg=rms(accel),
                ankle_change_deg=float(length(np.diff(turn,axis=0)).max()),
                relative_leg_peak_mm=float(snap.max()),relative_leg_rms_mm=rms(snap))


def foot_labels(world, skin, ids, tips, up, level, foot_index):
    # Separate the rear of the heel from the toes on the actual posed skin.
    gap = (skin[:,tips]@up).min(1)-level
    pos = world[:,foot_index,:3,3]
    axis = world[:,foot_index+1,:3,3]-pos
    local = skin[:,ids]-pos[:,None]
    dot = np.sum(local*axis[:,None],axis=2)
    back = np.where(dot<=0.,skin[:,ids]@up-level,np.inf).min(1)
    values = np.ones(len(skin),dtype=int)
    values[back<.014] = 3
    values[(gap>.017) & (back<.012)] = 2
    for a,b in runs(values==3):
        if b-a==1 and (a>0 or b<len(values)):
            values[a] = values[a-1] if a else values[b]
    return values


def ankle_projection(obs, x, y, protect, focal, center):
    """Bound image regressions even when a deep ankle drift fits a floor."""
    feet = obs.feet[:,:,0]
    reliable = (obs.foot_trust[:,:,0]>.35) & ~protect[:,None]
    old,new = (length(project(p[:,[70,75]],focal,center)-feet)*obs.scale[:,None]
               for p in (x,y))
    result = []
    for k in (0,1):
        use = reliable[:,k]
        if not use.any():
            result.append(dict(samples=0))
            continue
        delta = (new-old)[use,k]*1000.
        result.append(dict(samples=int(use.sum()),mean_increase_mm=float(delta.mean()),
                           p95_increase_mm=float(np.quantile(delta,.95)),
                           worst_increase_mm=float(delta.max())))
    return result


def verify(obs, world, new, skin, v, poses, state, support, feet, turn, protect, report,
           focal,center):
    up,level = obs.up,support['ground_offset']
    reasons = []
    if not all(np.isfinite(a).all() for a in (new,v,poses)):
        return ['nonfinite']
    if (np.max(np.abs(np.linalg.det(poses)-1.))>.0001 or
            np.max(np.abs(poses@transpose(poses)-np.eye(3)))>.0001):
        reasons.append('invalid_rotation')
    x,y = world[...,:3,3],new[...,:3,3]
    report['ankle_projection'] = ankle_projection(obs,x,y,protect,focal,center)
    for stats in report['ankle_projection']:
        if stats['samples'] and (stats['mean_increase_mm']>9. or
                stats['p95_increase_mm']>26. or stats['worst_increase_mm']>54.):
            reasons.append('ankle_projection')
            break
    upper = (y[:,1:68]-y[:,1:2])-(x[:,1:68]-x[:,1:2])
    report['relative_upper_mm'] = float(length(upper).max()*1000.)
    unchanged = float(length(y[protect]-x[protect]).max(initial=0.))
    if (report['relative_upper_mm']>.05 or unchanged>.00005 or
            np.abs(new[:,1:68,:3,:3]-world[:,1:68,:3,:3]).max()>.0001):
        reasons.append('protected_pose')
    before = (skin@up).min(1)-level
    after = (v@up).min(1)-level
    report['floor_min_mm'] = float(after.min()*1000.)
    report['new_penetration_mm'] = float(np.minimum(0.,after-np.minimum(0.,before)).min()*1000.)
    if report['new_penetration_mm']<-.5:
        reasons.append('ground')
    report['anchors'] = []
    report['old_anchor_change_mm'] = 0.
    report['old_gap_change_mm'] = 0.
    for side,ankle in enumerate((70,75)):
        key = ('left','right')[side]
        ids = support['sole_'+key]
        locked = state[:,side]>0
        rolling = length(turn[:,side])>0
        marker = ankle+rolling.astype(int)
        fixed = np.arange(len(x))[locked]
        drift = length((x-y)[fixed,marker[locked]]).max(initial=0.)
        unchanged_sole = locked & ~rolling
        delta = (skin[unchanged_sole][:,ids]@up).min(1)-(v[unchanged_sole][:,ids]@up).min(1)
        # In a forefoot roll the heel may leave the floor. Verify the same
        # toe skin before/after, plus the full-surface test for penetration.
        if rolling.any():
            if np.any(state[rolling,side]!=1):
                reasons.append('non_toe_roll')
            tips = support['toe_'+key]
            toe_before = skin[rolling][:,tips]
            toe_after = v[rolling][:,tips]
            height = (toe_after@up).min(1)
            delta = np.r_[delta,(toe_before@up).min(1)-height]
            patch = toe_before@up <= (toe_before@up).min(1,keepdims=True)+.006
            slip = length((toe_after-toe_before)[patch]).max(initial=0.)
            report['roll_patch_mm'] = max(report.get('roll_patch_mm',0.),float(1000.*slip))
            if slip>.002 or (height-level).max()>.008:
                reasons.append('toe_moved')
        report['old_anchor_change_mm'] = max(report['old_anchor_change_mm'],float(drift*1000.))
        report['old_gap_change_mm'] = max(report['old_gap_change_mm'],float(abs(delta).max(initial=0.)*1000.))
        for foot,a,b,mid in feet.patches:
            if side!=foot:
                continue
            sole = v[a:b,ids]
            ground = (sole@up).min(1)-level
            band = skin[mid,ids]@up
            patch = sole[:,band<band.min()+.006].mean(1)
            horizontal = patch-(patch@up)[:,None]*up
            slide = float(length(np.ptp(horizontal,axis=0))*1000.)
            labels = foot_labels(new[a:b],v[a:b],ids,support['toe_'+key],up,level,ankle)
            span = np.array([ground.min(),ground.max()])*1000.
            report['anchors'].append(dict(side=key,start=a,end=b-1,states=labels.tolist(),
                                          gap_mm=span.tolist(),slip_mm=slide))
            if slide>7. or span[0]<-.5 or span[1]>8.:
                reasons.append('unconfirmed_foot')
    if report['old_anchor_change_mm']>.05 or report['old_gap_change_mm']>1.8:
        reasons.append('prior_contact')
    old,solved = report['before'],report['after']
    rate = 30./obs.fps
    for key,margin in [('knee_change_deg',1.4*rate),('knee_rms_deg',.35*rate),
                       ('ankle_change_deg',1.4*rate),('relative_leg_peak_mm',10.*rate),
                       ('relative_leg_rms_mm',2.5*rate)]:
        if solved[key]>old[key]*1.09+margin:
            reasons.append(key)
    if (solved['travel_error_mm']>old['travel_error_mm']*1.07+1. or
            solved['fall_error_mm']>old['fall_error_mm']*1.06+1.5):
        reasons.append('motion_fidelity')
    if (not report['anchors'] and not any(
            solved[k]<old[k]*.94 and old[k]>.6 for k in
            ('fall_error_mm','travel_error_mm','knee_change_deg','ankle_change_deg'))):
        reasons.append('no_gain')
    try:
        json.dumps(report,allow_nan=False)
    except ValueError:
        reasons.append('nonfinite')
    return reasons
