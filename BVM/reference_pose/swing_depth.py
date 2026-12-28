"""Resolve depth discontinuities after toe-off."""

import numpy as np
from scipy.optimize import lsq_linear

from .automatic_support import runs


def correct(targets, observed_ankles, states, height_locked, pixels, confidence,
            normal, focal, image_size, fps, leg_length, body_height, kneeling=None):
    """Fit the unsupported depth residual while retaining the sole height."""
    result = targets.copy()
    if not np.isfinite(body_height) or body_height <= 0:
        return result, []
    horizon = max(2, round(.20*fps))
    kneeling = np.zeros(len(targets), dtype=bool) if kneeling is None else kneeling
    editable = np.zeros(len(targets), dtype=bool)
    for first, stop in runs(states == 0):
        # Toe-off supplies an observed moving heel and a grounded pivot.
        # Approaching an anchor is a different, potentially genuine impact.
        if first and states[first-1] == 1:
            window = max(horizon, round(.39*fps)) if kneeling[first] else horizon
            editable[first:min(first+window,stop)] = True
    inside = ((pixels > 3) & (pixels < np.asarray(image_size)-3)).all(axis=1)
    editable &= (height_locked | kneeling) & inside & (confidence > 2.5)
    if not editable.any():
        return result, []

    residual = targets[:, 2]-observed_ankles[:, 2]
    curvature = np.diff(np.eye(len(targets)), n=2, axis=0)
    before = np.where(kneeling[1:-1], curvature @ targets[:,2], curvature @ residual)
    step_scale = (25./fps)**2
    threshold = np.where(kneeling[1:-1], .085, .18)*leg_length*step_scale
    excessive = abs(before) > threshold
    if not excessive.any():
        return result, []
    affected = excessive @ (abs(curvature) > 0)
    changes = []
    for start, stop in runs(editable):
        if not affected[start:stop].any():
            continue
        selected = np.arange(start, stop)
        influenced = (abs(curvature[:, selected]) > 0).any(axis=1)
        operator = curvature[influenced][:, selected]
        # A braced opposite knee bounds this low-speed transition. The raw
        # monocular ankle depth can itself jump as the toe leaves the mat.
        braced = kneeling[start:stop].all()
        depth = result[:,2] if braced else result[:,2]-observed_ankles[:,2]
        old_curvature = curvature[influenced]@depth
        position = targets[selected]
        z = position[:, 2]
        if np.any(z <= .5) or abs(normal[1]) < .7:
            continue

        # Move along the plane at a constant projected x. A second unknown
        # cannot be resolved at a single camera ray without changing height.
        u = position[:, 0]/z
        tangent = np.column_stack((u, -(normal[0]*u+normal[2])/normal[1], np.ones(len(z))))
        image_y = position[:, 1]*focal/z + image_size[1]/2
        error_y = image_y-pixels[selected, 1]
        derivative = (tangent[:, 1]-position[:, 1]/z)*focal/z
        pixel_scale = max(3., .025*body_height)
        depth_scale = (max(.020, .052*leg_length*step_scale) if braced
                       else max(.025, .075*leg_length*step_scale))
        system = np.vstack((np.eye(len(z))/(.11*leg_length),
                            np.diag(derivative/pixel_scale), 2.*operator/depth_scale))
        rhs = np.r_[np.zeros(len(z)), -error_y/pixel_scale, -2.*old_curvature/depth_scale]
        bound = np.minimum(.22*leg_length, pixel_scale/np.maximum(abs(derivative), 1.e-8))
        solution = lsq_linear(system, rhs, bounds=(-bound, bound))
        if not solution.success:
            continue
        step = solution.x
        updated = position + tangent*step[:, None]
        updated_y = updated[:, 1]*focal/updated[:, 2] + image_size[1]/2
        if np.max(abs(updated_y-pixels[selected, 1])-abs(error_y)) > 1.1*pixel_scale:
            continue
        new_curvature = old_curvature+operator @ step
        if np.max(abs(new_curvature)) > .85*np.max(abs(old_curvature)):
            continue
        result[selected] = updated
        changes.append(dict(first=int(start), last=int(stop-1),
                            largest_depth_change_cm=float(100*abs(step).max())))
    return result, changes
