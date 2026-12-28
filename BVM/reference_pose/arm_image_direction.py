"""Recover the projected arm direction when two whole-body detectors agree."""
import numpy as np


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def project(points, focal):
    return points[..., :2] * focal / points[..., 2:]


def bearing(points):
    delta = np.diff(points, axis=-2)
    return np.arctan2(delta[..., 1], delta[..., 0])


def swivel_elbow(chain, angle):
    """Turn the elbow around the shoulder-to-wrist axis without moving either endpoint."""
    shoulder, elbow, wrist = np.moveaxis(chain, -2, 0)
    axis = wrist - shoulder
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-10)
    offset = elbow - shoulder
    radial = offset - (offset * axis).sum(axis=-1, keepdims=True) * axis
    turn = np.asarray(angle)[..., None]
    result = chain.copy()
    result[..., 1, :] += (np.cos(turn) - 1) * radial + np.sin(turn) * np.cross(axis, radial)
    return result


def evidence_angles(chain, first, second, focal, fps, occluded=None):
    """Angles are absolute changes of each projected segment, in radians."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    n = len(chain)
    if n < 3:
        return np.zeros((n, 2))
    old = project(chain, focal)
    old_length = np.linalg.norm(np.diff(old, axis=1), axis=-1)
    length3d = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
    radius = focal * length3d / chain[:, :-1, 2]
    initial = bearing(old)
    a, b = (wrap(bearing(track[..., :2]) - initial) for track in (first, second))
    # A short projected limb or a disputed endpoint cannot establish a bearing.
    quality = np.ones_like(a)
    for track, threshold in ((first, 2.7), (second, .58)):
        visible = np.isfinite(track).all(axis=-1) & (track[..., 2] > threshold)
        quality *= visible[:, 1:] & visible[:, :-1]
        lengths = np.linalg.norm(np.diff(track[..., :2], axis=1), axis=-1)
        quality *= np.clip((lengths / radius - .24) / .23, 0, 1)
    quality *= np.clip((old_length / radius - .22) / .22, 0, 1)
    quality *= np.clip((np.deg2rad(17) - abs(wrap(a-b))) / np.deg2rad(10), 0, 1)
    quality = np.nan_to_num(quality)
    if occluded is not None:
        quality[:, 0] *= ~occluded[:, 0]
        quality[:, 1] *= ~occluded.any(axis=1)
    # Correct only the signed discrepancy both detectors see.
    signed = np.maximum(0, np.minimum(a, b)) + np.minimum(0, np.maximum(a, b))
    target = np.nan_to_num(np.clip(signed, -.48, .48))
    eye = sparse.eye(n, format='csr')
    d = eye[1:] - eye[:-1]
    acceleration = d[1:] - d[:-1]
    ratio = fps / 30
    prior = .45 * ratio**2 * (d.T @ d) + 2.0 * ratio**4 * (acceleration.T @ acceleration)
    offsets = np.zeros_like(target)
    for k in range(2):
        q = quality[:, k]
        # The correction returns to neutral inside unobserved intervals.
        system = prior + sparse.diags(q + .18 + 2*(1-q))
        offsets[:, k] = spsolve(system.tocsc(), q*target[:, k])
    return offsets


def move_segments(chain, angles, focal):
    """Rotate each link at its original depth and preserve its actual 3-D length."""
    old_uv = project(chain, focal)
    old_dir = bearing(old_uv)
    result = chain.copy()
    for k in range(2):
        link = chain[:, k+1] - chain[:, k]
        # With dz fixed, the new xy endpoint lies on the projected ray and on
        # a circle centered at the new proximal joint in its own depth plane.
        unit = np.stack((np.cos(old_dir[:, k]+angles[:, k]), np.sin(old_dir[:, k]+angles[:, k])), axis=-1)
        offset = result[:, k, :2] * (link[:, 2:] / result[:, k, 2:])
        along = (offset*unit).sum(axis=1)
        radial = np.sum(link[:, :2]**2, axis=1) - np.sum(offset**2, axis=1) + along**2
        root = np.sqrt(np.maximum(0, radial))
        near, far = -along-root, -along+root
        old_distance = np.linalg.norm(old_uv[:, k+1]-old_uv[:, k], axis=-1)*chain[:, k+1, 2]/focal
        distance = np.where((near > 0) & (abs(near-old_distance) < abs(far-old_distance)), near, far)
        xy = offset + unit*distance[:, None]
        usable = (radial >= 0) & (distance > 0)
        result[:, k+1, :2] = result[:, k, :2] + np.where(usable[:, None], xy, link[:, :2])
    return result
