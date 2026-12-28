"""Repair sustained, independently observed screen errors on free arms only."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from reference_pose.arm_visibility import ARM_CHAINS
from reference_pose.automatic_support import runs
from reference_pose.motion_path import Path, log_rotation, transpose
from reference_pose.path_constraints import angle_terms, angle_prior, hinge, point_terms, segment_clearance
from reference_pose.path_digits import palm_rays, palm_terms


def length(v):
    return np.linalg.norm(v, axis=-1)


def corroborated(world, initial, primary, scores, other, focal, center, side, fps, blocked):
    """Require separation, repeated agreement and the original side of the arm.

    A detector dropping out on one sample can bridge two good runs, but
    never creates a constraint of its own. Distances are in camera metres.
    """
    if (primary is None or other is None or len(world)<7
            or other.ndim!=3 or other.shape[1]<63):
        return None
    joint = ARM_CHAINS[side][-1]
    target = primary[:,9+side]
    witness = other[:,(62,41)[side]]
    old = world[:,joint,:3,3]
    seed = initial[:,joint,:3,3]
    scale = old[:,2]/focal
    raw = seed[:,:2]/np.maximum(.1,seed[:,2:])*focal+center
    current = old[:,:2]/np.maximum(.1,old[:,2:])*focal+center
    error = length(current-target)*scale
    visible = ((scale>0.) & (seed[:,2]>.1) & ~blocked & (scores[:,9+side]>=3.25) & (witness[:,2]>=.34)
               & (length(target-primary[:,10-side])*scale>.15)
               & (length(witness[:,:2]-target)*scale<.042)
               & (length(raw-target)*scale<.050))
    visible[1:-1] &= length(np.diff(target, n=2, axis=0))*scale[1:-1] < .10
    bad = visible & (error>.09) & (error<.46)
    joined = bad.copy()
    joined[1:-1] |= bad[:-2] & bad[2:] & ~blocked[1:-1]
    pins = np.zeros(len(old), bool)
    for a,b in runs(joined):
        if bad[a:b].sum() >= max(4, round(.072*fps)):
            pins[a:b] = bad[a:b]
    if not pins.any():
        return None
    distance = distance_transform_edt(~pins)
    allowed = (distance <= max(4,round(.18*fps))) & ~blocked
    for a,b in runs(allowed):
        if not pins[a:b].any():
            allowed[a:b] = False
    return pins, visible & allowed, allowed, error


def recover(world, native, poses, primary, scores, other, focal, center, side, fps,
            evidence, hull):
    pins, visible, allowed, _ = evidence
    a,b,c = ARM_CHAINS[side]
    path = Path(world,native,[(a,b),(b,c),(c,c+11)],fps)
    path.fixed[~allowed] = True
    desired = path.target.copy()
    weight = np.ones(desired.shape[:2])
    target = primary[:,9+side]
    alt = other[:,(62,41)[side],:2]
    rays = (.80*target+.20*alt-center)/focal
    desired[visible,1,:2] = rays[visible]*desired[visible,1,2:]
    weight[visible,1] = 1.35
    # The original fit can guide elbow depth without imposing its shoulder
    # position on a torso that has since been moved to keep the feet planted.
    raw = native['transforms'][...,:3,3]
    elbow = primary[:,7+side]
    match = length(elbow-(raw[:,b,:2]/np.maximum(.1,raw[:,b,2:])*focal+center))
    reliable = (visible & (scores[:,7+side]>2.6)
                & (match*desired[:,0,2]/focal<.065))
    desired[reliable,0,:2] = (elbow[reliable]-center)/focal*desired[reliable,0,2:]
    weight[reliable,0] = 1.11
    palm = palm_rays(path, primary, scores, side, primary[:,[7+side,9+side]],
                     np.repeat(visible[:,None],2,axis=1), ~allowed, focal, fps)
    hand = (np.arange(len(world))[:,None]*9+6+np.arange(3)).ravel()
    def assemble(eq,r):
        local, lj = angle_terms(eq,path,r,[23.,26.,21.],[5.,6.,6.5],[3.2,3.8,4.],.76)
        hinge(eq,path,local,lj,1,(-1,1)[side],False)
        angle_prior(eq,native['poses'][:,c-1],local[:,2],lj[hand],18.)
        p,jac = point_terms(eq,path,r,desired,
                      [[.035,.035,.089],[.050,.050,.14],[.12,.12,.18]],
                      [.035,.058,.082],[.021,.034,.052],world[:,1,:3,3],weight)
        segment_clearance(eq,path,p,jac,hull)
        palm_terms(eq,path,p,jac,palm)
    rot = path.solve_descent(assemble)
    candidate = poses.copy()
    path.assign(candidate,rot)
    candidate[~allowed] = poses[~allowed]
    return candidate


def check_change(poses, candidate, wrist, fps, allowed):
    """A screen improvement cannot justify a wrist flip or a new arm pop."""
    def metrics(x):
        arm = x[:,wrist-3:wrist]
        step = arm[1:]@transpose(arm[:-1])
        acceleration = step[1:]@transpose(step[:-1])
        moving = allowed[1:] | allowed[:-1]
        changes = moving[1:] | moving[:-1]
        return (length(log_rotation(arm[allowed,2])).max(),
                length(log_rotation(step[moving])).max(),
                length(log_rotation(acceleration[changes])).max())
    if not np.isfinite(candidate[allowed]).all():
        return False
    limit, speed, accel = metrics(poses)
    angle, new_speed, new_accel = metrics(candidate)
    rate = 30./fps
    return (angle < max(limit+np.deg2rad(3.),np.deg2rad(87.))
            and new_speed < max(speed*1.12,np.deg2rad(17.)*rate)
            and new_accel < max(accel*1.12,np.deg2rad(6.)*rate**2))


def verify_pins(world, changed, target, focal, center, evidence):
    pins, visible, _, error = evidence
    xy = changed[:,:2]/np.maximum(.1,changed[:,2:])*focal + center
    after = length(xy-target)*world[:,2]/focal
    if (not np.isfinite(after[visible]).all()
            or after[pins].mean()>.60*error[pins].mean()
            or (after[visible]-error[visible]).max()>.035):
        return None
    return dict(samples=int(pins.sum()), before_mm=round(float(error[pins].mean()*1000),2),
                after_mm=round(float(after[pins].mean()*1000),2))
