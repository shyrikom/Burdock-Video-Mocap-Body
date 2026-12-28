"""Recover the knee on its rigid hip–ankle circle using the entire shot."""
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares


def unit(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-9)


def fit(leg, seed, pixels, scores, focal, center, fps):
    """Inputs are consecutive frames in camera space. Both end joints are fixed."""
    hip, knee, ankle = leg.transpose(1, 0, 2)
    axis = unit(ankle - hip)
    pivot = hip + axis * np.sum((knee - hip) * axis, axis=-1, keepdims=True)
    radial = knee - pivot
    tangent = np.cross(axis, radial)
    def candidates(angle):
        return pivot[:, None] + radial[:, None]*np.cos(angle)[..., None] + tangent[:, None]*np.sin(angle)[..., None]

    def project(p):
        return p[..., :2] * focal / p[..., 2:] + center

    count = len(hip)
    if count < 3:
        return knee.copy()
    length = (np.linalg.norm(knee-hip, axis=1) + np.linalg.norm(ankle-knee, axis=1))
    pixel_size = focal * length / hip[:, 2]
    sigma = np.maximum(2., .025*pixel_size)
    good = np.isfinite(pixels).all((1, 2)) & np.isfinite(scores).all(1)
    confidence = np.where(good, np.clip((np.min(scores, axis=1)-1.5)/3., 0., 1.), 0.)
    pixels = np.where(good[:, None, None], pixels, project(leg))
    measured = pixels[:, 1]
    baseline_error = np.linalg.norm(project(knee)-measured, axis=1)
    if not np.any((confidence>.25) & (baseline_error>2*sigma)):
        return knee.copy()
    seed_image = project(seed)
    # Use the native three-dimensional front/back choice only when the
    # projected seed agrees with the observed knee relative to its ankle.
    image_delta = (seed_image[:, 1]-seed_image[:, 2]) - (pixels[:, 1]-pixels[:, 2])
    seed_weight = confidence / (1.+(np.linalg.norm(image_delta, axis=1)/(2*sigma))**2)
    su = unit(seed[:, 1]-seed[:, 0])
    sl = unit(seed[:, 2]-seed[:, 1])
    def errors(points):
        bearing = (project(points)-measured[:, None]) / sigma[:, None, None]
        upper = unit(points-hip[:, None])
        lower = unit(ankle[:, None]-points)
        dirs = np.concatenate((upper-su[:, None], lower-sl[:, None]), axis=-1)
        return bearing*np.sqrt(confidence[:, None, None]), dirs*np.sqrt(seed_weight[:, None, None])/.28

    # An image ray can fit either side of the circle. Choose a continuous
    # path of actual knee positions before doing local sub-step refinement.
    angles = np.deg2rad(np.arange(-120., 121., 4.))
    points = candidates(angles)
    obs, prior = errors(points)
    data_cost = (2*(np.sqrt(1+obs**2)-1)).sum(-1) + np.sum(prior**2, axis=-1)
    trust = (.6 + 2*(1-confidence))[:, None]
    data_cost += (angles*trust)**2
    last = data_cost[0].copy()
    parent = np.zeros((count, len(angles)), dtype=int)
    jump = ((angles[:, None]-angles[None, :])*fps/5.)**2
    for i in range(1, count):
        cost = last[:, None] + jump
        parent[i] = cost.argmin(axis=0)
        last = cost.min(axis=0) + data_cost[i]
    path = [int(last.argmin())]
    for i in range(count-1, 0, -1):
        path.append(parent[i, path[-1]])
    initial = angles[path[::-1]]
    eye = sparse.eye(count, format='csr')
    d1 = eye[1:]-eye[:-1]
    d2 = d1[1:]-d1[:-1]
    design = sparse.vstack([sparse.kron(eye, np.ones((9,1))), abs(d1), abs(d2)], format='csr')
    def residual(a):
        obs, prior = errors(candidates(a[:, None]))
        robust = obs[:, 0]/np.sqrt((np.sqrt(1+obs[:, 0]**2)+1)/2)
        local = np.column_stack((robust, prior[:, 0], a*trust[:, 0]))
        return np.r_[local.ravel(), (d1@a)*fps/5., (d2@a)*(fps/30.)**2/.08]
    solution = least_squares(residual, initial, jac_sparsity=design,
                             bounds=(angles[0], angles[-1]), max_nfev=60)
    if not solution.success:
        raise RuntimeError(solution.message)
    fitted = candidates(solution.x[:, None])[:, 0]
    benefit = baseline_error-np.linalg.norm(project(fitted)-measured, axis=1)
    supported = (confidence>.25) & (baseline_error>2*sigma) & (benefit>.5*sigma)
    edges = np.flatnonzero(np.diff(np.r_[False,supported,False])).reshape(-1,2)
    weight = np.zeros(count)
    time = np.arange(count)
    for first, end in edges:
        if end-first >= max(2, round(.10*fps)):
            distance = np.maximum(first-time, time-end+1)
            weight = np.maximum(weight, np.clip(1-distance/(.16*fps), 0., 1.))
    weight = weight**2*(3-2*weight)
    result = candidates((weight*solution.x)[:, None])[:, 0]
    return np.where(weight[:, None]>0, result, knee)
