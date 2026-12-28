"""Recover bilateral clavicle elevation from the observed shoulder line."""
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from scipy.sparse import diags, vstack
from scipy.spatial.transform import Rotation

from .contact import between
from .grip import set_world, world_fk


def solve(poses, translations, skeleton, observations, focal, fps):
    """Return local joint rotations. Both feet, spine and head keep their input motion."""
    world = np.stack([world_fk(p, t, skeleton) for p, t in zip(poses, translations)])
    count = len(poses)
    positions = world[..., :3, 3]
    pivots = positions[:, [12, 40]]
    shoulders = positions[:, [13, 41]]
    centers = shoulders.mean(axis=1)
    rays = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    points = np.array([o['xy'] for o in observations])[:, [5, 6]]
    score = np.array([o['scores'] for o in observations])[:, [5, 6]].min(axis=1)
    vector = points[:, 0] - points[:, 1]
    span = np.linalg.norm(vector, axis=1)
    normal = np.stack([-vector[:, 1], vector[:, 0]], axis=1) / np.maximum(span[:, None], 1)
    projected = lambda xyz: focal * xyz[..., :2] / np.maximum(xyz[..., 2:], 1e-8)
    width = focal*np.linalg.norm(shoulders[:, 0]-shoulders[:, 1], axis=1)/np.maximum(centers[:, 2], 1e-8)
    # A near-profile pair does not constrain bilateral elevation. Also discard
    # reversed or missing landmarks rather than fitting a different arm.
    old = projected(shoulders)
    aligned = np.sum((old[:, 0]-old[:, 1])*vector, axis=1)>0
    weight = np.clip((score-1.4)/3, 0, 1)*np.clip((span/np.maximum(width, 1)-.24)/.42, 0, 1)
    valid = np.isfinite(normal).all(axis=1) & np.isfinite(weight) & aligned & (span>8)
    normal = np.where(valid[:, None], normal, 0)
    weight = np.where(valid, weight, 0)
    # A sustained signed residual is stronger evidence than disagreement
    # within a couple of pixels, especially on an already accurate capture.
    raw_line = np.sum((old[:,0]-old[:,1])*normal, axis=1)
    window = 2*int(round(.07*fps))+1
    bias = abs(median_filter(np.where(valid,raw_line,0),size=window,mode='nearest'))
    jitter = median_filter(abs(np.diff(raw_line,prepend=raw_line[:1])),size=window,mode='nearest')
    uncertainty = np.maximum(1.5,jitter)
    weight *= np.clip((bias-.5*uncertainty)/(1.5*uncertainty),0,1)
    # Skin landmarks and anatomical pivots are distinct positions. Do not
    # refit a well-matched clip for residuals smaller than this marker offset.
    credible = weight>.35
    relative_bias = bias/np.maximum(span,1)
    if credible.any() and np.median(relative_bias[credible])<.035 and np.max(relative_bias[credible])<.10:
        return poses.copy(), np.zeros(count)
    if not weight.any():
        return poses.copy(), np.zeros(count)
    arm = shoulders - pivots
    def residual(angles):
        rot = Rotation.from_rotvec(rays*angles[:, None]).as_matrix()
        uv = projected(pivots + arm@rot.transpose(0, 2, 1))
        # Relative coordinates remove crop shifts and marker-to-pivot offsets
        # shared by both sides. Temporal terms apply to the correction only.
        line = np.sum((uv[:, 0]-uv[:, 1])*normal, axis=1)
        dt_scale = fps/30.
        return np.r_[weight*line/1.8, angles/.16, np.diff(angles)*dt_scale/.038,
                     np.diff(angles, n=2)*dt_scale**2/.012]
    eye = diags([np.ones(count)], [0], format='csr')
    blocks = [eye, eye]
    if count>1:blocks.append(eye[1:]+eye[:-1])
    if count>2:blocks.append(eye[2:]+eye[1:-1]+eye[:-2])
    fit = least_squares(residual, np.zeros(count), bounds=(-.23,.23), loss='soft_l1',
                        jac_sparsity=vstack(blocks) if count>1 else None, max_nfev=35)
    rotations = Rotation.from_rotvec(rays*fit.x[:, None]).as_matrix()
    corrected = poses.copy()
    for i, (q, t) in enumerate(zip(corrected, translations)):
        original = world[i]
        for collar, upper, lower, wrist in ((12,13,14,15),(40,41,42,43)):
            set_world(q,original,collar,rotations[i]@original[collar,:3,:3],skeleton)
            for joint, child in ((upper,lower),(lower,wrist)):
                now = world_fk(q,t,skeleton)
                old_dir = original[child,:3,3]-original[joint,:3,3]
                new_dir = original[child,:3,3]-now[joint,:3,3]
                set_world(q,now,joint,between(old_dir,new_dir)@original[joint,:3,:3],skeleton)
            now = world_fk(q,t,skeleton)
            set_world(q,now,wrist,original[wrist,:3,:3],skeleton)
    return corrected, fit.x
