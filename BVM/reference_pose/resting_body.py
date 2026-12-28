"""Recognize a supported transition onto the back before fitting the surface."""

import numpy as np

from .automatic_support import runs


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-8)


def project(points, focal, center):
    return points[..., :2] * focal / np.maximum(points[..., 2:], .12) + center


def resting_body_evidence(world, xy, scores, frames, fps, normal, floor, focal, center):
    """Return phase and contact evidence, or None when the resting pose is uncertain.

    This pass handles a transition ending in a stationary supine pose. It
    requires image evidence and native geometry to agree that the actor is
    low and horizontal. A horizontal body during flight is insufficient.
    """
    if len(frames) < max(9, round(.55 * fps)) or xy.shape[1] < 23:
        return None

    shoulders, hips = world[:, [13, 41]], world[:, [68, 73]]
    axis = shoulders.mean(1) - hips.mean(1)
    torso_scale = np.median(np.linalg.norm(axis, axis=-1))
    chest = unit(np.cross(shoulders[:, 0] - shoulders[:, 1], axis)) @ normal
    low = (hips.mean(1) @ normal - floor) < .65 * torso_scale
    horizontal = abs(unit(axis) @ normal) < .47

    shoulder_image, hip_image = xy[:, [5, 6]].mean(1), xy[:, [11, 12]].mean(1)
    axis_image = shoulder_image - hip_image
    image_scale = max(12., np.median(np.linalg.norm(axis_image, axis=-1)))
    visible = (scores[:, [5, 6, 11, 12]] > 3.1).sum(1) >= 3
    image_horizontal = abs(unit(axis_image)[:, 1]) < .52
    trunk_motion = np.linalg.norm(np.gradient((shoulder_image + hip_image) * .5, axis=0), axis=-1)
    steady = trunk_motion * fps < .70 * image_scale
    low_and_long = low & horizontal & image_horizontal
    on_back = low_and_long & (chest > .66)

    phases = list(runs(on_back))
    if not phases:
        return None
    lo, hi = phases[-1]
    if hi != len(frames) or hi - lo < max(7, round(.52 * fps)):
        return None
    last_stationary = max(lo, hi - max(4, round(.33 * fps)))
    tail = slice(last_stationary, hi)
    if np.mean((visible & steady)[tail]) < .72:
        # At a distance, hip and shoulder detections can alternate by a few
        # pixels on a stationary subject. Check sustained image position as
        # well as instantaneous velocity before rejecting the final contact.
        trunk = np.stack((shoulder_image[tail], hip_image[tail]), axis=1)
        window = visible[tail]
        samples = trunk[window]
        if len(samples) < 7 or window.mean() < .8:
            return None
        trunk_center = np.median(samples, axis=0)
        spread = np.quantile(np.linalg.norm(samples-trunk_center, axis=-1), .90, axis=0)
        drift = np.linalg.norm(np.median(samples[-3:], axis=0)
                               - np.median(samples[:3], axis=0), axis=-1)
        if spread.max() > .13 * image_scale or drift.max() > .10 * image_scale:
            return None

    first = max(0, lo - round(.40 * fps))
    low_frames = np.flatnonzero(low_and_long[first:lo + 1])
    first += int(low_frames[0])
    selected = slice(first, hi)
    times = frames[selected]
    index = np.arange(len(frames))
    influence = np.clip((index - first) / max(2, round(.14 * fps)), 0., 1.)
    supine = np.clip((chest + .35) / 1.12, 0., 1.) * low_and_long

    def schedule(values):
        return np.column_stack((times, values[selected])).tolist()

    # Infer heel support from the observed heel, not the orientation of a
    # previously detected sole plant. During a recoil either foot may lift.
    ankles = world[:, [70, 75]]
    heel_plane = ankles - (ankles @ normal - floor)[..., None] * normal
    heel_y = project(heel_plane, focal, center)[..., 1] - xy[:, [19, 22], 1]
    heel_step = np.linalg.norm(np.gradient(xy[:, [19, 22]], axis=0), axis=-1) * fps / image_scale
    heels = np.clip((.24 - heel_y / image_scale) / .12, 0., 1.)
    heels *= np.clip((2.0 - heel_step) / 1.1, 0., 1.)
    heels *= np.clip((scores[:, [19, 22]] - 2.8) / 1.2, 0., 1.)

    far_side = int(np.argmax(np.median(shoulders[last_stationary:hi, :, 2], axis=0)))
    near_side = 1 - far_side
    wrist_id = 9 + near_side
    wrist_step = np.linalg.norm(np.gradient(xy[:, wrist_id], axis=0), axis=-1) * fps / image_scale
    wrist_low = xy[:, wrist_id, 1] > shoulder_image[:, 1] + .04 * image_scale
    wrist_evidence = np.clip((scores[:, wrist_id] - 3.1) / .9, 0., 1.)
    palm = influence * wrist_evidence * wrist_low * np.clip((1.8 - wrist_step) / 1.1, 0., 1.)
    rest = np.clip((index - last_stationary + round(.12 * fps)) / max(2, round(.17 * fps)), 0., 1.)
    toe_lift = (xy[:, [19, 22], 1] - xy[:, [17, 20], 1]) / image_scale
    above_heel = np.clip((toe_lift - .055) / .10, 0., 1.)
    above_heel *= np.clip((scores[:, [17, 20]] - 3.1) / 1.4, 0., 1.)
    near_label, far_label = ('left', 'right') if near_side == 0 else ('right', 'left')
    return {
        'start': int(times[0]), 'influence': schedule(influence),
        'back_support': schedule(supine), 'upward_gaze': schedule(supine * .8),
        'resting_limbs': schedule(rest), 'near_hand': near_label,
        'toe_lift': [schedule(rest * above_heel[:, side]) for side in range(2)],
        'lower_far_hand': bool(np.median(scores[last_stationary:hi, 9 + far_side]) < 3.4),
        'supports': {
            'pelvis': schedule(influence),
            'chest': schedule(influence * (.4 + .6 * supine)),
            'skull': schedule(influence * (.3 + .7 * supine)),
            near_label + '_palm': schedule(palm),
            'left_heel': schedule(heels[:, 0]), 'right_heel': schedule(heels[:, 1]),
        },
        'review_frames': sorted({int(times[0]), int(frames[lo]), int(frames[last_stationary]), int(times[-1])}),
    }
