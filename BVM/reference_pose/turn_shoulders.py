"""Share a verified look over the shoulder with the chest, keeping both wrists fixed."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .arm_visibility import ARM_CHAINS, forearm_inside_torso
from .contact import two_bone
from .grip import set_world, world_fk
from .head_balance import TRAGUS
from .head_profile import yaw_axis, wrap


def chest_delta(world, vertices, points, observations, up, focal, fps, center, crossings):
    """Use the same small world rotation for thorax and head on a turn.

    A face alone can suggest an anatomically implausible neck twist. Require
    both shoulders to favor the same adjustment, measured by two independent
    image tracks. Fit the *correction* only. Hidden frames supply no target.
    """
    n = len(world)
    zero = np.zeros(n)
    if (not crossings or n < 9 or not 0 < fps <= 240 or len(observations) != n
            or points.ndim != 3 or points.shape[0] != n or points.shape[1] < 7
            or any(min(len(row['xy']), len(row['scores'])) < 7 for row in observations)):
        return zero, {}
    ids = np.arange(n)
    origin = world[:, 4, :3, 3]
    yaw = yaw_axis(up)
    theta = wrap(yaw(world[:, 7, :3, 1]) - yaw(-world[:, 7, :3, 3]))
    span = np.zeros(n, dtype=bool)
    for edge in crossings:
        span |= np.abs(ids-edge) <= .26*fps

    ears = vertices[:, TRAGUS].mean(axis=2)
    near = ears[:, :, 2].argmin(axis=1)
    eye = world[ids, 10+near, :3, 3] + .010*world[:, 7, :3, 1]
    xyz = np.stack([vertices[:, 4512], eye, ears[ids, near],
                    world[:, 13, :3, 3], world[:, 41, :3, 3]], axis=1)
    group = np.stack([np.zeros(n, int), 1+near, 3+near, np.full(n, 5), np.full(n, 6)], axis=1)
    tracks = np.array([row['xy'][:7] for row in observations], dtype=float)[ids[:, None], group]
    scores = np.array([row['scores'][:7] for row in observations], dtype=float)[ids[:, None], group]
    second = points[ids[:, None], group]

    def project(delta):
        turn = Rotation.from_rotvec(delta*up).as_matrix()
        loc = (xyz-origin[:, None]) @ turn.swapaxes(-1, -2) + origin[:, None]
        return loc[:, :, :2]*focal/np.maximum(.001, loc[:, :, 2:]) + center

    base = project(0.)
    slope = (project(.04)-project(-.04))/.08
    observed = (second[:, :, :2]+tracks)/2
    scale = np.linalg.norm(xyz[:, 0]-xyz[:, 2], axis=1)*focal/np.maximum(.01, xyz[:, 0, 2])
    visible = span & (scale > 15.) & (abs(theta) > np.deg2rad(85)) & (abs(theta) < np.deg2rad(147))
    visible &= (scores[:, :3].min(1) > 4.15) & (second[:, :3, 2].min(1) > .76)
    visible &= (scores[:, 3:].min(1) > 3.) & (second[:, 3:, 2].min(1) > .76)
    visible &= np.linalg.norm(tracks-second[:, :, :2], axis=2).max(1) < .42*scale
    visible &= np.linalg.norm(observed-base, axis=2).max(1) < .90*scale
    err = observed-base
    direction = np.sum(err*slope, axis=2)
    ok = visible & (direction[:, :3].sum(1)*direction[:, 3:].sum(1) > 0)
    if not np.any(ok):
        return zero, {}
    # Require several adjacent witnesses, not isolated votes across a clip.
    cuts = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
    for a, b in cuts.reshape(-1, 2):
        if b-a < max(3, round(.06*fps)):
            ok[a:b] = False
    if not ok.any():
        return zero, {}

    weights = np.array([1.2, 1., .8, .45, .45])
    prior = np.maximum(5., scale)
    force = np.where(ok, (direction @ weights)/prior**2, 0.)
    drag = np.where(visible, (np.sum(slope*slope, axis=2) @ weights)/prior**2, 0.)
    acc = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n), format='csr')
    jerk = diags([1., -3., 3., -1.], [0, 1, 2, 3], shape=(n-3, n), format='csr')
    rate = fps/30.
    system = diags(drag+.85) + 5.*rate**4*(acc.T@acc) + 8.*rate**6*(jerk.T@jerk)
    delta = spsolve(system.tocsc(), force)
    limit = np.deg2rad(5.)
    confidence = np.clip(1.-distance_transform_edt(~ok)/max(4, round(.18*fps)), 0., 1.)
    delta = limit*np.tanh(delta/limit)*confidence**2*(3.-2.*confidence)
    delta[abs(delta) < np.deg2rad(.02)] = 0.
    if (not np.isfinite(delta).all() or abs(delta).max() < np.deg2rad(1.)
            or np.max(abs(np.diff(delta)))*fps > np.deg2rad(94.)):
        return zero, {}
    after = observed-project(delta[:, None])

    def error(mask, subset):
        return [float(np.sqrt(np.mean(np.sum(x[mask, subset]**2, axis=-1)))) for x in (err, after)]
    face, shoulders = error(ok, slice(0, 3)), error(ok, slice(3, 5))
    all_seen = error(visible, slice(None))
    if (face[1] > .92*face[0] or shoulders[1] > .95*shoulders[0] or all_seen[1] > .99*all_seen[0]):
        return zero, {}
    return delta, dict(reliable=int(ok.sum()), face_px=face, shoulder_px=shoulders,
                       all_visible_px=all_seen, max_yaw_deg=float(np.degrees(abs(delta).max())))


def counter_rotate_arms(q, translation, native, world, delta, up):
    """Solve only the two arm chains. Start from the existing elbow branch."""
    ids = np.flatnonzero(delta)
    candidate = q[ids].copy()
    for pose, i in zip(candidate, ids):
        base = world[i]
        turn = Rotation.from_rotvec(delta[i]*up).as_matrix()
        set_world(pose, base, 4, turn@base[4, :3, :3], native)
        for chain in ARM_CHAINS:
            a, b, c = chain
            prev = base[list(chain), :3, 3]
            fk = world_fk(pose, translation[i], native)
            shifted = prev + (fk[a, :3, 3]-prev[0])
            u, l, elbow, end, _ = two_bone(*shifted, prev[2], base[a, :3, :3], base[b, :3, :3])
            if np.linalg.norm(end-prev[2]) > .0001 or np.linalg.norm(elbow-prev[1]) > .03:
                return None
            for j, rot in zip(chain, (u, l, base[c, :3, :3])):
                set_world(pose, world_fk(pose, translation[i], native), j, rot, native)
    return candidate


def safe_follow(original, fitted, vertices, proposed, faces, focal, ids, fps):
    """Audit the decoded surface and actual FK, including entry and exit."""
    targets = [1, 2, 3, 15, 43, 68, 69, 70, 71, 73, 74, 75, 76]
    prior = original[ids]
    if not (np.isfinite(fitted).all() and np.isfinite(proposed).all()):
        return {}
    drift = np.linalg.norm(fitted[:, targets, :3, :] - prior[:, targets, :3, :], axis=(2, 3)).max()
    shift = np.linalg.norm(fitted[:, 7, :3, 3]-prior[:, 7, :3, 3], axis=1).max()
    if drift > .0001 or shift > .032:
        return {}
    before = forearm_inside_torso(prior, vertices[ids], faces, focal)
    after = forearm_inside_torso(fitted, proposed, faces, focal)
    if np.any(after & ~before):
        return {}
    check = [4, 7, 13, 14, 41, 42]
    residual = np.zeros((len(original), len(check), 3))
    rotations = fitted[:, check, :3, :3] @ prior[:, check, :3, :3].swapaxes(2, 3)
    residual[ids] = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(len(ids), -1, 3)
    if (np.linalg.norm(residual, axis=2).max() > np.deg2rad(10.) or
            np.linalg.norm(np.diff(residual, axis=0), axis=2).max()*fps > np.deg2rad(156.) or
            np.linalg.norm(np.diff(residual, n=2, axis=0), axis=2).max()*(fps/60.)**2 > np.deg2rad(1.4)):
        return {}
    return dict(fixed_drift=float(drift), max_head_shift_mm=float(shift*1000), added_arm_intersections=0)
