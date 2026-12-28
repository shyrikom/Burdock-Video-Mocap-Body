"""Repair reversals and rapid association changes in an occluded arm."""

import numpy as np
from scipy.spatial.transform import Rotation

from .arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_occlusion
from .grip import set_world, world_fk
from .hidden_arm import relative_rotations, runs
from .occlusion_curve import between_observations


def angular_steps(world, chain):
    orientation = world[..., :3, :3][:, chain]
    updates = orientation[1:] @ orientation[:-1].swapaxes(-1, -2)
    angles = np.degrees(Rotation.from_matrix(updates.reshape(-1, 3, 3)).magnitude())
    return angles.reshape(-1, len(chain))


def bridge(poses, translation, native, world, chain, trusted_elbow, lo, hi, taper,
           observed=None, influence=1.):
    indices = np.arange(lo + 1, hi)
    first, last = max(0, lo-1), min(len(world), hi+2)
    local = relative_rotations(world[first:last], chain)
    visible = np.zeros(last-first, dtype=bool) if observed is None else observed[first:last]
    path = [between_observations(local[:, j], lo-first, hi-first, visible, influence)
            for j in range(len(chain))]
    trial = poses[indices].copy()
    predicted = world[lo:hi+1].copy()
    joints = np.asarray(chain) - 1
    for k, i in enumerate(indices):
        heading = world[i, 4, :3, :3]
        for rank, joint in enumerate(chain):
            if rank == 0 and trusted_elbow[i]:
                heading = world[i, joint, :3, :3]
                continue
            heading = heading @ path[rank][k]
            evaluated = world_fk(trial[k], translation[i], native)
            set_world(trial[k], evaluated, joint, heading, native)
        if i == hi - 1 and taper < 1.:
            original = poses[i, joints]
            offset = Rotation.from_matrix(trial[k, joints] @ original.swapaxes(-1, -2)).as_rotvec()
            trial[k, joints] = Rotation.from_rotvec(taper * offset).as_matrix() @ original
        predicted[k+1] = world_fk(trial[k], translation[i], native)
    return trial, predicted


def reversal_windows(bounce, hidden, blocked, strength, fps):
    for trigger in np.flatnonzero(bounce) + 1:
        if not hidden[trigger-1:trigger+2].all():
            continue
        lo = max(0, trigger - max(2, round(.10 * fps)))
        limit = min(len(hidden)-1, trigger + max(2, round(.18 * fps)))
        resume = np.flatnonzero(strength[trigger+2:limit+1] >= 3.3)
        if not len(resume):
            continue
        hi = trigger + 2 + int(resume[0])
        stop = min(len(hidden), hi + max(2, round(.10 * fps)))
        # A confident wrist reading must be backed by a ray outside the torso.
        if hidden[lo:hi].all() and np.any(~blocked[hi:stop] & (strength[hi:stop] >= 4.)):
            yield lo, hi, 'detector_reversal'


def angular_windows(large, hidden, blocked, strength, motion, torso_pixels, fps):
    for start, stop in runs(large & hidden[:-1]):
        if stop >= len(hidden) - 1 or stop - start > max(2, round(fps * .11)):
            continue
        if not blocked[stop]:
            confirmed = ~blocked[stop:stop+3] & (strength[stop:stop+3] >= 4.)
            if not confirmed.any():
                continue
            hi, reason = stop, 'reappearing_wrist'
        else:
            if stop - start < 2 or not hidden[stop:stop+2].all():
                continue
            # Require an out-and-back image reading in the middle of a hidden
            # run. A large real out-of-plane swing is valid by itself.
            first, last = motion[[start, stop - 1]]
            span = np.linalg.norm([first, last], axis=1)
            cosine = np.dot(first, last) / max(1.e-8, span.prod())
            if cosine > -.65 or span.min() < .20 * torso_pixels[start] * 25. / fps:
                continue
            hi, reason = stop + 1, 'hidden_wrist_reversal'
        lo = start + 1 - max(2, round(fps * .12))
        if lo >= 0 and hidden[lo:hi].all():
            yield lo, hi, reason


def wrist_step(world, bone, focal):
    wrist = world[:, bone, :3, 3]
    image = wrist[:, :2] / wrist[:, 2:] * focal
    return float(np.linalg.norm(np.diff(image, axis=0), axis=1).max())


def wrist_seam(world, bone, focal):
    """Acceleration across entry and exit, relative to the moving chest."""
    points = world[:, :, :3, 3][:, [bone, 4]]
    image = points[..., :2]/points[..., 2:]*focal
    relative = image[:, 0]-image[:, 1]
    acceleration = np.linalg.norm(np.diff(relative, n=2, axis=0), axis=1)
    return float(np.linalg.norm(acceleration[[0, -1]]))


def propose(params, native, world, mesh, faces, xy, scores, focal, fps):
    poses = params['poses'].copy()
    changed = np.zeros(len(world), dtype=bool)
    accepted = []
    if len(world) < 6:
        return poses, changed, accepted

    shoulders, hips = xy[:, [5, 6]].mean(1), xy[:, [11, 12]].mean(1)
    chest = (shoulders + hips) * .5
    torso_size = np.linalg.norm(shoulders - hips, axis=1)
    positions = world[..., :3, 3]
    source_frames = params['source_frames']
    for side, chain in enumerate(ARM_CHAINS):
        strength = scores[:, 9+side]
        motion = np.diff(xy[:, 9+side] - chest, axis=0)
        length = np.linalg.norm(motion, axis=1)
        reversal = (motion[1:] * motion[:-1]).sum(1) / np.maximum(1.e-9, length[1:] * length[:-1])
        bounce = (reversal < -.65) & (np.minimum(length[:-1], length[1:]) > .2 * torso_size[1:-1] * 30. / fps)
        large = angular_steps(world, chain).max(1) > 44. * 25. / fps
        if not bounce.any() and not large.any():
            continue
        blocked = torso_occlusion(positions[:, chain[1:]], mesh, faces, focal)[0]
        hidden = blocked[:, 1] & (strength < 3.3)
        far_arm = positions[:, chain[0], 2] - positions[:, ARM_CHAINS[1-side][0], 2] > .08
        trusted_elbow = ~blocked[:, 0] & (scores[:, 7+side] >= 4.)
        observed = ~blocked[:, 1] & (strength >= 3.7) & (scores[:, 7+side] >= 3.5)
        handled = np.zeros(len(world), dtype=bool)
        windows = [*reversal_windows(bounce, hidden, blocked[:, 1], strength, fps),
                   *angular_windows(large, hidden & far_arm, blocked[:, 1], strength, motion, torso_size, fps)]
        for lo, hi, reason in windows:
            sample = slice(lo, hi+1)
            if handled[sample].any():
                continue
            surface = mesh[sample]
            original = world[sample]
            old_intersection = forearm_inside_torso(original, surface, faces, focal)[:, side]
            old_steps = angular_steps(original, chain).max(0)
            old_wrist = wrist_step(original, chain[-1], focal)
            tapers = (1.,) if reason == 'detector_reversal' else (1., .8, .65, .5)
            options = [(taper, 0.) for taper in tapers]
            exterior = slice(max(0,lo-1), min(len(world),hi+2))
            old_seam = wrist_seam(world[exterior],chain[-1],focal)
            if observed[lo] and observed[hi]:
                options[:0] = [(1., .8),(1., .45)]
            for taper, influence in options:
                trial, fitted = bridge(poses, params['translation'], native, world, chain,
                                       trusted_elbow, lo, hi, taper, observed, influence)
                still_hidden = torso_occlusion(fitted[:-1, chain[-1], :3, 3], mesh[lo:hi], faces, focal)[0]
                intersection = forearm_inside_torso(fitted, surface, faces, focal)[:, side]
                if not still_hidden.all() or np.any(intersection & ~old_intersection):
                    continue
                new_steps = angular_steps(fitted, chain).max(0)
                new_wrist = wrist_step(fitted, chain[-1], focal)
                if reason == 'detector_reversal':
                    if new_wrist > .73 * old_wrist:
                        continue
                elif new_steps.max() > .8 * old_steps.max():
                    continue
                if influence:
                    exterior_trial = world[exterior].copy()
                    exterior_trial[lo+1-exterior.start:hi-exterior.start] = fitted[1:-1]
                    if wrist_seam(exterior_trial,chain[-1],focal) > old_seam:
                        continue
                poses[lo+1:hi] = trial
                changed[lo+1:hi] = True
                handled[sample] = True
                record = dict(side=side, reason=reason, source_frames=source_frames[lo+1:hi].tolist(),
                              maximum_wrist_step_px=[old_wrist, new_wrist],
                              maximum_angular_step_deg=[old_steps.tolist(), new_steps.tolist()],
                              boundary_velocity_weight=influence)
                if reason != 'hidden_wrist_reversal':
                    record['first_observed_frame'] = int(source_frames[hi])
                accepted.append(record)
                break
    return poses, changed, accepted
