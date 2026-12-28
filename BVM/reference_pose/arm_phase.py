"""Correct fast wrist timing against repeated video exposures."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .arm_reappearance import angular_steps
from .arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_occlusion
from .contact import two_bone
from .grip import set_world, world_fk


def repeated_exposures(distance):
    """Find a repeated cadence, excluding isolated still or blurred frames."""
    distance = np.asarray(distance, dtype=float)
    if len(distance) < 9:
        return np.array([], dtype=int)
    near = np.minimum(distance[:-2], distance[2:])
    repeats = np.flatnonzero((distance[1:-1] < .75) & (distance[1:-1] < .26*near)) + 2
    if len(repeats) < 3:
        return np.array([], dtype=int)
    spacing = np.diff(repeats)
    period = np.median(spacing)
    if period < 2 or np.mean(abs(spacing-period) <= 1) < .8:
        return np.array([], dtype=int)
    return repeats


def phase_changes(projected, primary, alternate, size, repeats):
    """Fit a correction to the original exposure times in each agreeing axis."""
    if len(repeats) == 0:
        return []
    edges = np.flatnonzero(~np.isin(np.arange(1,len(projected)), repeats))+1
    groups = np.split(np.arange(len(projected)), edges)
    times = np.array([group.mean() for group in groups])
    primary = np.array([np.median(primary[g],axis=0) for g in groups])
    alternate = np.array([np.median(alternate[g],axis=0) for g in groups])
    pixels = (primary[:,:2] + alternate[:,:2])*.5
    agree = (abs(primary[:,:2]-alternate[:,:2]) < max(5.,.045*size))
    agree &= ((primary[:,2] > 2.45) & (alternate[:,2] > .58))[:,None]
    current = np.stack([np.interp(times,np.arange(len(projected)),axis) for axis in projected.T],axis=1)
    changes = []
    for g in range(1,len(groups)-2):
        if len(groups[g]) != 2:
            continue
        samples = times[g-1:g+3]
        visual = pixels[g-1:g+3]
        speed = np.diff(visual,axis=0)/np.diff(samples)[:,None]
        error = visual-current[g-1:g+3]
        reliable = agree[g-1:g+3].all(axis=0)
        fast = (np.min(np.abs(speed[:2]),axis=0) > .075*size) & (speed[0]*speed[1] > 0)
        mistimed = (np.min(np.abs(error[1:3]),axis=0) > .055*size) & (error[1]*error[2] > 0)
        axes = reliable & fast & mistimed
        if not axes.any():
            continue
        lo,hi = groups[g-1][0],groups[g+2][-1]+1
        if changes and lo < changes[-1]['stop']:
            continue
        offsets = np.zeros_like(visual)
        offsets[1:3] = np.clip(error[1:3],-.2*size,.2*size)*axes
        curve = PchipInterpolator(samples,offsets,axis=0,extrapolate=False)
        change = np.nan_to_num(curve(np.arange(lo,hi)))
        changes.append(dict(start=lo,stop=hi,delta=change,times=samples,
                            evidence=visual,axes=axes))
    return changes


def reachable_point(pixel, wrist, shoulder, lengths, focal, center):
    ray = np.r_[(pixel-center)/focal,1.]
    ray /= np.linalg.norm(ray)
    along = shoulder@ray
    radius = lengths.sum()-.003
    radius_squared = radius*radius - np.sum((shoulder-along*ray)**2)
    if radius_squared < 0.:
        return None
    span = np.sqrt(radius_squared)
    depth = np.clip(wrist[2]/ray[2],along-span,along+span)
    target = depth*ray
    if np.linalg.norm(target-shoulder) < abs(lengths[0]-lengths[1])+.004:
        return None
    return target


def solve_wrist(pose, translation, native, world, chain, pixel, camera, depth_shift=0.):
    focal, center = camera
    shoulder, elbow, wrist = world[chain,:3,3]
    lengths = np.linalg.norm(np.diff(world[chain,:3,3],axis=0),axis=1)
    preferred = wrist + [0., 0., depth_shift]
    target = reachable_point(pixel, preferred, shoulder, lengths, focal, center)
    if target is None or np.linalg.norm(target-wrist) > .45*lengths.sum():
        return None
    trial = pose.copy()
    upper, lower, *_ = two_bone(shoulder, elbow, wrist, target,
                                world[chain[0],:3,:3], world[chain[1],:3,:3])
    for joint, rotation in zip(chain, (upper, lower, world[chain[-1],:3,:3])):
        set_world(trial, world_fk(trial, translation, native), joint, rotation, native)
    return trial, world_fk(trial, translation, native)


def depth_path(poses, translation, native, old, mesh, faces, camera, chain, side,
               pixels, active, before, limit):
    """Choose a small depth displacement on the same image ray with reachable neighbours."""
    focal, _ = camera
    options = []
    for i, is_active in enumerate(active):
        if not is_active:
            options.append([(poses[i], old[i], 0.)])
            continue
        points = old[i, chain, :3, 3]
        arm_length = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
        candidates = []
        for amount in np.arange(-4,5)*min(.01,.02*arm_length):
            fit = solve_wrist(poses[i], translation[i], native, old[i], chain, pixels[i], camera, amount)
            if fit is None:
                continue
            pose, world = fit
            inside = forearm_inside_torso(world[None], mesh[i:i+1], faces, focal)[0,side]
            if not np.any(inside & ~before[i,side]):
                candidates.append((pose, world, amount))
        if not candidates:
            return None
        options.append(candidates)

    costs = np.zeros(len(options[0]))
    parents = []
    for previous, following in zip(options, options[1:]):
        start = np.stack([item[1][chain,:3,:3] for item in previous])
        end = np.stack([item[1][chain,:3,:3] for item in following])
        relative = end[None] @ start[:,None].swapaxes(-1,-2)
        angles = np.degrees(Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude())
        allowed = angles.reshape(len(previous),len(following),len(chain)).max(2) <= limit
        z0 = np.asarray([item[2] for item in previous])
        z1 = np.asarray([item[2] for item in following])
        cost = costs[:,None] + z1[None]**2 + (z1[None]-z0[:,None])**2
        cost[~allowed] = np.inf
        parents.append(cost.argmin(axis=0))
        costs = cost.min(axis=0)
    if not np.isfinite(costs).any():
        return None
    index = costs.argmin()
    selected = [options[-1][index]]
    for parent, previous in zip(reversed(parents), reversed(options[:-1])):
        index = parent[index]
        selected.append(previous[index])
    return tuple(np.stack(values) for values in zip(*reversed(selected)))


def fit_change(params, native, world, mesh, faces, camera, side, change, fps):
    focal,center = camera
    chain = list(ARM_CHAINS[side])
    lo,hi = change['start'],change['stop']
    region = slice(lo,hi)
    old = world[region]
    original = old[:,chain[-1],:3,3]
    pixel = original[:,:2]*focal/original[:,2:]+center
    held = old[:,chain[1:]]
    unsafe,_ = torso_occlusion(held[:,:,:3,3],mesh[region],faces,focal)
    active = np.linalg.norm(change['delta'],axis=1) > .25
    if np.any(unsafe[active,1]):
        return None
    before = forearm_inside_torso(old,mesh[region],faces,focal)
    peak = angular_steps(old,chain).max()
    limit = max(24.*30/fps, peak+1.)
    sample = change['times'][1:3]-lo
    want = change['evidence'][1:3,change['axes']]

    def error(points):
        value = np.stack([np.interp(sample,np.arange(hi-lo),axis) for axis in points[:,change['axes']].T],axis=1)
        return float(np.sqrt(np.mean((value-want)**2)))

    evidence_before = error(pixel)
    for gain in (1., .85, .7, .6):
        trial = params['poses'][region].copy()
        solved = old.copy()
        for i in np.flatnonzero(active):
            fit = solve_wrist(trial[i], params['translation'][lo+i], native, old[i], chain,
                              pixel[i]+gain*change['delta'][i], camera)
            if fit is None:
                break
            trial[i], solved[i] = fit
        else:
            after = forearm_inside_torso(solved,mesh[region],faces,focal)
            peak_after = angular_steps(solved,chain).max()
            if np.any(after & ~before) or peak_after > limit:
                continue
            wrist = solved[:,chain[-1],:3,3]
            evidence_after = error(wrist[:,:2]*focal/wrist[:,2:]+center)
            if evidence_after <= .70*evidence_before:
                return trial, active, dict(image_error_px=[evidence_before,evidence_after],
                                           max_arm_step_deg=[float(peak),float(peak_after)])
    for gain in (1., .8):
        path = depth_path(params['poses'][region], params['translation'][region], native, old,
                          mesh[region], faces, camera, chain, side, pixel+gain*change['delta'],
                          active, before, limit)
        if path is None:
            continue
        trial, solved, depth = path
        wrist = solved[:,chain[-1],:3,3]
        evidence_after = error(wrist[:,:2]*focal/wrist[:,2:]+center)
        if evidence_after <= .70*evidence_before:
            return trial, active, dict(image_error_px=[evidence_before,evidence_after],
                                       max_arm_step_deg=[float(peak),float(angular_steps(solved,chain).max())],
                                       maximum_wrist_depth_adjustment_mm=float(1000*np.abs(depth).max()))
    return None
