"""Fit rigid limb trajectories when camera depth is less certain than image motion."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class SurfaceConstraint:
    fraction: np.ndarray
    sign: np.ndarray
    boundary: np.ndarray


def project(points, focal, center):
    return points[..., :2] / np.maximum(points[..., 2:], .1) * focal + center


def depth_acceleration(points):
    relative = points[:, 1:, 2] - points[:, :1, 2]
    return np.abs(np.diff(relative, n=2, axis=0))


def fit(points, image, scores, focal, center, fps, constraints=()):
    """Reconstruct both limb segments, preserving lengths and the proximal joint."""
    points = np.asarray(points, dtype=float)
    count = len(points)
    if count < 5 or not np.isfinite(points).all() or np.min(points[..., 2]) <= .1:
        return points
    start = points[:, :1]
    offsets = np.diff(points, axis=1)
    projected = project(points[:, 1:], focal, center)
    visible = np.isfinite(image).all(-1) & np.isfinite(scores) & (scores >= 2.2)
    target = np.where(visible[..., None], image, projected)
    weight = np.where(visible, np.clip((scores-2.0)/2.8, 0., 1.), 0.)
    # Fast changes visible on screen still contribute at full weight. The
    # acceleration penalty only acts along camera depth relative to the limb root.
    pixel_sigma = 2.1 * np.clip(focal/950., .75, 1.65)
    depth_sigma = .022 * (30./fps)**2

    def evaluate(flat):
        rotations = Rotation.from_rotvec(flat.reshape(-1, 3))
        directions = rotations.apply(offsets.reshape(-1, 3)).reshape(count, 2, 3)
        return start + directions.cumsum(axis=1)

    def residual(flat):
        joints = evaluate(flat)
        screen = project(joints, focal, center)
        image_delta = (screen-target) / (2.2*pixel_sigma)
        robust = image_delta / np.sqrt(1.+(image_delta/2.5)**2)
        correction = joints-points[:, 1:]
        depth = (joints-start)[..., 2]
        blocks = [((screen-projected)/pixel_sigma).ravel(),
                  (robust*weight[..., None]).ravel(),
                  (correction[..., 2]/.090).ravel(),
                  (flat/.65),
                  (np.diff(depth, n=2, axis=0)/depth_sigma).ravel()]
        for rule in constraints:
            samples = (1.-rule.fraction)*joints[:, :1, 2] + rule.fraction*joints[:, 1:, 2]
            blocks.append((np.maximum(0., rule.sign*(rule.boundary-samples))/.010).ravel())
        return np.concatenate(blocks)

    pixels_per_frame = 4
    pattern = lil_matrix((count*16+(count-2)*2+sum(rule.boundary.size for rule in constraints),count*6), dtype=np.int8)
    cursor = 0
    for width in (pixels_per_frame,pixels_per_frame,2,6):
        for i in range(count):
            pattern[cursor+i*width:cursor+(i+1)*width,i*6:(i+1)*6] = 1
        cursor += count*width
    for i in range(count-2):
        pattern[cursor+2*i:cursor+2*i+2,i*6:(i+3)*6] = 1
    cursor += (count-2)*2
    for rule in constraints:
        width = rule.boundary.shape[1]
        for i in range(count):
            pattern[cursor+i*width:cursor+(i+1)*width,i*6:(i+1)*6] = 1
        cursor += count*width
    optimum = least_squares(residual, np.zeros(count*6), jac_sparsity=pattern.tocsr(),
                            bounds=(-.65,.65), max_nfev=34, ftol=4e-5)
    return np.concatenate((start, evaluate(optimum.x)), axis=1)
