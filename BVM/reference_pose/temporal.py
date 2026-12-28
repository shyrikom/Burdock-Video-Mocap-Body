"""Offline, centered local-polynomial smoothing on SO(3).

The regression is evaluated in each sample's tangent space. It never filters
Euler components, quaternion signs, bone lengths, or individual mesh vertices.
This suppresses sample noise; it cannot recover unseen motion or correct a
systematically wrong pose. No causal/real-time latency claim is made.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def window_frames(fps, span_seconds=0.267):
    """Odd window with approximately span_seconds between first/last samples."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be finite and positive')
    return max(3, int(round(span_seconds * fps / 2)) * 2 + 1)


def _windows(count, fps, span_seconds):
    width = min(window_frames(fps, span_seconds), count)
    for i in range(count):
        start = min(max(i - width // 2, 0), count - width)
        ids = np.arange(start, start + width)
        x = (ids - i) / fps
        design = np.stack([x ** p for p in range(min(2, width - 1) + 1)], axis=1)
        # Least-squares quadratic evaluated at the current sample (x == 0).
        yield ids, np.linalg.pinv(design)[0]


def smooth_positions(values, fps, span_seconds=0.267):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return values.copy()
    if not np.isfinite(values).all():
        raise ValueError('Non-finite positions')
    return np.stack([np.tensordot(weights, values[ids], axes=(0, 0))
                     for ids, weights in _windows(len(values), fps, span_seconds)])


def smooth_rotations(matrices, fps, span_seconds=0.267):
    """Input (time, ..., 3, 3); output proper rotation matrices, same times."""
    matrices = np.asarray(matrices, dtype=np.float64)
    if matrices.shape[-2:] != (3, 3) or not np.isfinite(matrices).all():
        raise ValueError('Expected finite rotation matrices')
    if len(matrices) < 2:
        return matrices.copy()
    shape = matrices.shape
    flat = matrices.reshape(len(matrices), -1, 3, 3)
    out = np.empty_like(flat)
    for i, (ids, weights) in enumerate(_windows(len(flat), fps, span_seconds)):
        # Each chart is centered on R_i. Shortest relative logarithms are local;
        # a sequence can cross +/-180 or complete a full turn without wrapping.
        relative = np.swapaxes(flat[i], -1, -2)[None] @ flat[ids]
        logs = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
        logs = logs.reshape(len(ids), -1, 3)
        delta = np.tensordot(weights, logs, axes=(0, 0))
        out[i] = flat[i] @ Rotation.from_rotvec(delta).as_matrix()
    return out.reshape(shape)


def rotation_metrics(before, after, fps):
    before = np.asarray(before).reshape(len(before), -1, 3, 3)
    after = np.asarray(after).reshape(len(after), -1, 3, 3)
    def logs(m):
        return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(m.shape[:-2] + (3,))
    deviation = np.linalg.norm(logs(after @ np.swapaxes(before, -1, -2)), axis=-1)
    result = dict(mean_change_deg=float(np.degrees(deviation).mean()),
                  p95_change_deg=float(np.percentile(np.degrees(deviation), 95)),
                  max_change_deg=float(np.degrees(deviation).max()))
    for label, seq in [('before', before), ('after', after)]:
        # Angular velocity in the parent coordinate frame; acceleration is a
        # continuity proxy only, NOT a measurement of ground-truth accuracy.
        velocity = logs(seq[1:] @ np.swapaxes(seq[:-1], -1, -2)) * fps
        acceleration = np.diff(velocity, axis=0) * fps
        result[label] = dict(max_step_deg=float(np.degrees(np.linalg.norm(velocity, axis=-1)).max()/fps),
                             acceleration_rms_deg_s2=float(np.degrees(np.sqrt(np.mean(acceleration**2)))))
    return result
