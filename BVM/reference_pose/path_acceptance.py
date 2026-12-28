"""Decide whether a proposed trajectory can replace a previously solved capture.

Check the decoded skeleton and skin, including the support surface. The optimiser's
own residual is not an independent measure of plantar drift or contact loss.
"""
import json

import numpy as np

from reference_pose.limb_depth import project
from reference_pose.path_support import length


def validate_frames(frames, native, geometry, motion, state):
    n = len(frames)
    if (np.ndim(frames) != 1 or not np.array_equal(frames, native)
            or not np.array_equal(frames, geometry) or motion.shape != (n, 78, 4, 4)
            or state.shape != (n, 2) or np.any(np.diff(frames) <= 0)):
        raise ValueError('SOMA skeleton, skin and ground support must share a capture range.')


def planted_drift(before, after, skin, vertices, info, soles, supported, shift, up, rolling=None):
    """Measure on the physical anchor, and independently on its contact band.

    A toe pivot must preserve the toe, not the heel. The two explicit
    corrections replace a false hold and have their own target positions.
    """
    endpoint = []
    sole = []
    height = []
    for side, idx in enumerate(soles):
        pivot, _, _, heel, restored, targets = info[side]
        ankle = 70 + 5*side
        hold = supported[:, side] | restored | heel
        new = after[:, ankle:ankle+2, :3, 3] - shift[:, None]
        old = before[:, ankle:ankle+2, :3, 3].copy()
        changed = heel | restored
        old[changed] = targets[changed]
        pin = np.where(pivot, 1, 0)
        vector = (new - old)[np.arange(len(pin)), pin]
        articulating = np.zeros(len(pin),bool) if rolling is None else rolling[:,side]
        # A heel roll keeps the ankle fixed along the floor. Its height is
        # determined by the actual sole, just as for an articulated toe pivot.
        vector[articulating] -= (vector[articulating]@up)[:,None]*up
        error = length(vector)
        endpoint.append(error[hold].max(initial=0.))
        fixed = hold & ~changed
        if fixed.any():
            base = skin[fixed][:, idx]
            final = vertices[fixed][:, idx] - shift[fixed, None]
            gap = base @ up
            low = gap.min(1)
            band = gap <= low[:, None] + .007
            # Moving toe skin is not a rigid anchor. Each roll separately
            # passed a before/after slip test on its shared contact patch.
            # All frames still have to satisfy the same vertical tolerance.
            band[articulating[fixed]] = False
            sole.append(np.quantile(length(final-base)[band], .95) if band.any() else 0.)
            height.append(np.abs((final @ up).min(1)-low).max())
        else:
            sole.append(0.)
            height.append(0.)
    return {k: (1000.*np.asarray(a)).tolist() for k,a in
            (('anchor_mm',endpoint), ('sole_drift_mm',sole), ('sole_height_mm',height))}


def visible_errors(before, after, tracks, focal, center):
    """Measure screening errors on trusted image observations in equivalent mm."""
    result = {}
    for label, joints, (xy, confidence) in tracks:
        if xy is None:
            continue
        valid = (confidence > .76) & np.isfinite(xy).all(-1)
        if valid.sum() < 6:
            continue
        ref = before[..., :3, 3][:, joints]
        scale = ref[..., 2]/focal
        def stats(w):
            screen = project(w[..., :3, 3][:, joints], focal, center)
            values = (length(screen-xy)*scale)[valid]
            return np.round(1000.*np.quantile(values, [.5, .95]), 3).tolist()
        result[label] = [stats(before), stats(after)]
    return result


def reject_reasons(report, poses, world, skin, fps):
    """An improvement in a single score cannot override a broken contact."""
    reasons = []
    if not all(np.isfinite(a).all() for a in (poses, world, skin)):
        return ['nonfinite']
    # NaN is unordered, so a threshold test would silently accept a bad
    # metric. Reject it before the pending capture replaces the previous one.
    try:
        json.dumps(report,allow_nan=False)
    except ValueError:
        return ['nonfinite']
    if (np.abs(np.linalg.det(poses)-1.).max() > .0001
            or np.abs(poses @ poses.swapaxes(-1, -2)-np.eye(3)).max() > .0001):
        reasons.append('rotation')
    for key, limit in [('anchor_mm',.05), ('sole_drift_mm',6.), ('sole_height_mm',1.8)]:
        if max(report[key]) > limit:
            reasons.append(key)
    if report['palm_drift_mm'] > .5:
        reasons.append('palm_anchor')
    for key in ('floor_penetration_mm','hand_penetration_mm'):
        if min(report[key]) < -.5:
            reasons.append(key)
    if report['contact_gap_mm'] > 8.:
        reasons.append('contact_lost')
    if any(lo < -.5 or hi > 9. for _,lo,hi in report['knees']):
        reasons.append('knee_contact')
    if report.get('knee_slide_mm',0.) > 25.:
        reasons.append('knee_slide')
    if report['collision']:
        reasons.append('torso_collision')
    for label, (old, new) in report['image_mm'].items():
        if new[0] > old[0]+12. or new[1] > old[1]+35.:
            reasons.append('image_'+label)
    gain = False
    rate = 30./fps
    # Third difference of positions, second difference of joint angles.
    # Use noise floors scaled by the sample period on nearly static takes.
    noise = np.array([1.5*rate**3, 7.*rate**3, .5*rate**2, 2.*rate**2])
    for key in ('arms', 'legs', 'upper'):
        old, new = np.asarray(report[key])
        if not np.isfinite([old,new]).all() or (new > old*1.08+noise).any():
            reasons.append('new_spike_'+key)
        gain |= bool(np.any((new < old*.94) & (old > noise)))
    if not gain:
        reasons.append('no_measurable_gain')
    return reasons
