"""Recover the knee plane from the observed leg shape with fixed hip and ankle."""
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares


def fit_plane(hip, knee, ankle, image_leg, confidence, focal, center, fps):
    """Inputs are one leg on a single time grid, in camera meters and pixels."""
    if len(hip)<3:
        return knee.copy(),np.zeros(len(hip))
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    def project(p):
        return p[:, :2] / p[:, 2:] * focal + center

    axis = unit(ankle - hip)
    pivot = hip + axis * np.sum((knee - hip) * axis, axis=1, keepdims=True)
    radial = knee - pivot
    tangent = np.cross(axis, radial)

    # Compare the observed triangle in coordinates attached to its ends.
    # A bias in the track of either end otherwise masquerades as knee twist.
    valid = np.isfinite(image_leg).all(axis=(1,2)) & np.isfinite(confidence)
    image_leg = np.where(valid[:,None,None],image_leg,0.)
    confidence = np.where(valid,confidence,0.)
    observed_axis = image_leg[:, 2] - image_leg[:, 0]
    reference_length = np.linalg.norm(observed_axis, axis=1)
    observed_unit = unit(observed_axis)
    observed_side = observed_unit[:, ::-1] * [-1, 1]
    relative = (image_leg[:, 1] - image_leg[:, 0]) / np.maximum(reference_length[:, None], 1.)
    along = np.sum(relative * observed_unit, axis=1)
    cross = np.sum(relative * observed_side, axis=1)
    projected_axis = project(ankle) - project(hip)
    goal = project(hip) + along[:, None] * projected_axis + cross[:, None] * projected_axis[:, ::-1] * [-1, 1]
    weight = np.sqrt(np.clip(confidence, 0, 1) * np.clip((reference_length - 25.) / 65., 0, 1))
    count = len(knee)
    eye = sparse.eye(count, format="csr")
    d1 = eye[1:] - eye[:-1]
    d2 = d1[1:] - d1[:-1]
    design = sparse.vstack([eye, eye, eye, abs(d1), abs(d2)]).tocsr()
    def points(angle):
        return pivot + np.cos(angle[:, None]) * radial + np.sin(angle[:, None]) * tangent

    def residual(angle):
        err = (project(points(angle)) - goal) * weight[:, None] / 4.
        return np.r_[err.T.ravel(), angle / .23, d1 @ angle * (fps / 30.) / .071,
                     d2 @ angle * (fps / 30.) ** 2 / .032]

    result = least_squares(residual, np.zeros(count), jac_sparsity=design, bounds=(-.75, .75),
                           loss="soft_l1", max_nfev=80, ftol=2e-6)
    if not result.success:
        raise RuntimeError(result.message)
    return points(result.x), result.x
