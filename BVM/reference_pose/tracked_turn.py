"""Correct a mistimed rear head turn on the portable two-detector path."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .head_profile import yaw_axis, wrap


def _profile_crossing(curve, width, valid, t0, direction, fps, min_width):
    """Require opposing profiles and a broad, reversed ear baseline at the transition.

    A tracker may estimate a nose through the back of the head. Use only the
    *time* at which its side changes, checked against the ears and both
    visible flanks. Never constrain a hidden nose to that pixel location.
    """
    ids = np.arange(len(curve))
    offset = direction * curve
    good = (np.abs(ids - t0) < .18 * fps) & valid & (width < -min_width)
    flips = np.flatnonzero(good[1:] & good[:-1] & (offset[:-1] >= 0.) & (offset[1:] < 0.))
    if len(flips) != 1:
        return None
    i = int(flips[0])
    step = offset[i] - offset[i + 1]
    if step < .05 or width[i:i + 2].mean() > width[good].min() * .80:
        return None
    t = i + offset[i] / step
    left = valid & (ids < t) & (ids > t - .115 * fps)
    right = valid & (ids > t) & (ids < t + .115 * fps)
    if min(left.sum(), right.sum()) < max(2, int(.045 * fps)):
        return None
    if np.median(offset[left]) < .16 or np.median(offset[right]) > -.16:
        return None
    if np.any(offset[left] < -.08) or np.any(offset[right] > .08):
        return None
    return float(t)


def _bounded_residual(delta, chest, head, up, fps):
    """Bound the angle relative to the chest. Filter only the correction."""
    delta = gaussian_filter1d(delta, .016 * fps)
    chest = chest.transpose(0, 2, 1).astype(float)

    def amount(fraction):
        rotation = Rotation.from_rotvec((delta * fraction)[:, None] * up).as_matrix()
        return Rotation.from_matrix(chest @ rotation @ head).magnitude()

    ceiling = np.maximum(np.deg2rad(83.), amount(0.) + .005)
    low, high = np.zeros(len(delta)), np.ones(len(delta))
    for _ in range(11):
        mid = .5 * (low + high)
        good = amount(mid) <= ceiling
        low[good], high[~good] = mid[good], mid[~good]
    limit = delta * low
    target = limit
    for _ in range(4):
        target = gaussian_filter1d(target, .010 * fps)
        target = np.clip(target, np.minimum(limit, 0.), np.maximum(limit, 0.))
    return target ** 3 / (target ** 2 + .006 ** 2)


def _limit_speed(theta, change, direction, before, after, fps):
    """Return a safe gain or zero if this would create a new snap or reversal."""
    ids = np.arange(len(theta))
    segment = np.abs(ids - before) < .19 * fps
    original = direction * np.diff(theta[segment])
    correction = direction * np.diff(change[segment])
    upper = 1.39 * original.max()
    lower = min(-.018 * 60. / fps, original.min() - .012 * 60. / fps)
    room = np.where(correction > 0., upper - original, original - lower)
    gain = min(1., float(np.min(room / np.maximum(np.abs(correction), 1e-8))))
    if gain <= 0.:
        return 0.
    velocity = original + correction * gain
    if np.max(abs(np.diff(velocity))) > max(.15 * (60. / fps) ** 2,
                                         1.38 * np.max(abs(np.diff(original)))):
        return 0.
    result = theta + change * gain
    edges = np.flatnonzero(np.abs(np.diff(wrap(result))) > np.pi)
    nearby = edges[np.abs(edges - before) < .12 * fps]
    if len(nearby) != 1:
        return 0.
    i = nearby[0]
    gap = wrap(result[i] - np.pi)
    speed = wrap(result[i + 1] - result[i])
    if abs(speed) < .005 or abs(i - gap / speed - after) > .69 * abs(after - before):
        return 0.
    return gain


def lag_correction(world, track, observations, up, focal, fps, pitch=None):
    """Retime yaw through brief occlusions confirmed by two face detectors.

    Return a world-up residual, keeping the source timeline, root, shoulders
    and all limbs intact. Calibrated for 24–120 fps with the actor upright.
    """
    n = len(world)
    zero = np.zeros(n)
    if (n < 12 or not np.isfinite(focal) or focal <= 0
            or not np.isfinite(fps) or fps < 20 or fps > 160
            or len(observations) != n or np.shape(track) != (n, 7, 3)
            or not np.isfinite(track).all()
            or not all(len(r.get('scores', ())) >= 5 and len(r.get('xy', ())) >= 5
                       for r in observations)):
        return zero, {}
    head = world[:, 7, :3, :3].astype(float)
    middle = world[:, 7, :3, 3].astype(float)
    if pitch is not None:
        head = Rotation.from_rotvec(pitch[:, None] * head[:, :, 2]).as_matrix() @ head
    yaw = yaw_axis(up)
    theta = wrap(yaw(head[:, :, 1]) - yaw(-middle))
    edges = np.flatnonzero(np.abs(np.diff(theta)) > np.pi)
    if not len(edges) or not np.isfinite(theta).all():
        return zero, {}
    ref = np.dstack(([r['xy'][:5] for r in observations], [r['scores'][:5] for r in observations]))
    if ref.shape != (n, 5, 3) or not np.isfinite(ref).all():
        return zero, {}
    right = np.cross(middle, up)[:, :2]
    right /= np.maximum(1e-6, np.linalg.norm(right, axis=1)[:, None])
    # Nominal projected ear separation. Use it for quality thresholds only.
    unit = .15 * focal / np.maximum(.01, middle[:, 2])
    face = track[:, :5]

    def evidence(x):
        h = (x[:, :, :2] * right[:, None, :]).sum(axis=2)
        nose = h[:, 0] - .5 * (h[:, 3] + h[:, 4])
        return nose / unit, (h[:, 3] - h[:, 4]) / unit

    main, ears = evidence(ref)
    other, ears2 = evidence(face)
    gap = np.linalg.norm(face[:, :, :2] - ref[:, :, :2], axis=2)
    upright = head[:, :, 0] @ up
    valid = (unit > 15.) & (upright > .73) & (np.min(face[:, :, 2], axis=1) > .70)
    valid &= (ref[:, 0, 2] > 3.2) & (np.min(ref[:, :, 2], axis=1) > 2.7)
    valid &= (np.median(gap, axis=1) < .49 * unit) & (gap[:, 0] < .65 * unit)
    ids = np.arange(n)
    continuous = np.unwrap(theta)
    turns = []
    result = zero.copy()
    for edge in edges:
        direction = np.sign(theta[edge])
        speed = direction * wrap(theta[edge + 1] - theta[edge])
        if speed < .01:
            continue
        center = edge + (np.pi - abs(theta[edge])) / speed
        a = _profile_crossing(main, ears, valid, center, direction, fps, .58)
        b = _profile_crossing(other, ears2, valid, center, direction, fps, .31)
        if a is None or b is None or abs(a - b) > max(.9, .018 * fps):
            continue
        t = .6 * a + .4 * b
        dt = t - center
        if abs(dt) < max(.65, .021 * fps) or abs(dt) > .081 * fps:
            continue
        active = np.abs(ids - center) <= .135 * fps
        phase = direction * wrap(theta[active] - np.pi)
        if len(phase) < 4:
            continue
        changes = np.diff(phase) * fps / 30.
        if (phase[0] > -1.13 or phase[-1] < 1.13 or changes.min() < -.04
                or changes.max() > .85 or upright[active].min() < .73):
            continue
        # Keep the nearer profile longer, then ease into the observed exit.
        span = np.where((ids - t) * dt < 0., .088, .048) * fps
        weight = np.exp(-.5 * ((ids - t) / span) ** 2)
        change = np.interp(ids - dt * weight, ids, continuous) - continuous
        change[abs(ids - t) > .31 * fps] = 0.
        if np.max(np.abs(change)) > 1.3 or np.any((abs(result) > .001) & (abs(change) > .001)):
            continue
        target = _bounded_residual(change, world[:, 4, :3, :3], head, up, fps)
        gain = _limit_speed(continuous, target, direction, center, t, fps)
        if gain <= 0. or np.max(abs(target * gain)) > 1.05:
            continue
        result += target * gain
        turns.append([int(edge), round(float(center), 3), round(t, 3)])
    if not turns or not np.isfinite(result).all():
        return zero, {}
    return result, dict(tracked_crossings=turns, max_shift_deg=round(float(np.rad2deg(abs(result).max())), 2))
