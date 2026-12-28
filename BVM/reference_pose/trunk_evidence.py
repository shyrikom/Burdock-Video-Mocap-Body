"""Fit lumbar and thoracic inclination from two independently observed image tracks."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation

from .arm_reach import from_shoulder
from .contact import between
from .grip import world_fk, set_world


def signed_inclination(line):
    return np.arctan2(line[..., 0], -line[..., 1])


def wrapped(x):
    return np.arctan2(np.sin(x), np.cos(x))


def fit(world, body_track, native_track, focal, fps):
    # Native observations and FK share the SOMA joint definitions. RTMW has
    # independent anatomical shoulder/hip centres, used only for gross lean.
    pos = world[..., :3, 3]
    idx = [68, 73, 13, 41, 2, 4, 5]
    points = pos[:, idx]
    n = len(points)
    ray = pos[:, 2] / np.linalg.norm(pos[:, 2], axis=1, keepdims=True)

    def project(x):
        return x[..., :2] / x[..., 2:] * focal

    def measure(q):
        gross = signed_inclination(q[:, 2:4].mean(1) - q[:, :2].mean(1))
        curve = wrapped(signed_inclination(q[:, 6] - q[:, 5])
                        - signed_inclination(q[:, 5] - q[:, 4]))
        return np.stack([gross, curve], axis=1)

    def moved(a, b):
        # Both axial corrections use the same sight line, so they commute.
        # The arms and the neck are children of the chest.
        rot = Rotation.from_rotvec(ray * a[:, None]).as_matrix()
        upper = Rotation.from_rotvec(ray * b[:, None]).as_matrix()
        result = points.copy()
        for j in (2, 3, 6):
            result[:, j] = points[:, 5] + np.einsum('nij,nj->ni', upper, points[:, j] - points[:, 5])
        result[:, 2:] = points[:, 4, None] + np.einsum('nij,nkj->nki', rot, result[:, 2:] - points[:, 4, None])
        return result

    base = measure(project(points))
    obs = native_track[:, np.array(idx)-1]
    native_angles = measure(obs[..., :2])
    gross = signed_inclination(body_track[:, 2:, :2].mean(1) - body_track[:, :2, :2].mean(1))
    e1, e2 = wrapped(gross - base[:, 0]), wrapped(native_angles[:, 0] - base[:, 0])
    confidence = np.minimum(np.clip((body_track[..., 2].min(1)-1.5)/2, 0, 1),
                            np.clip((obs[..., 2].min(1)-.35)/.4, 0, 1))
    confidence = np.nan_to_num(confidence)
    # Only the part supported by both detectors can move the shoulders.
    shared = np.where(e1 * e2 > 0, np.sign(e1)*np.minimum(abs(e1), abs(e2)), 0)
    # Subpixel estimates of short spine segments are unavailable on a 64-row
    # detector heatmap. Measure curvature only beyond its spatial resolution.
    spans = np.minimum(np.linalg.norm(obs[:, 6, :2]-obs[:, 5, :2],axis=1),
                       np.linalg.norm(obs[:, 5, :2]-obs[:, 4, :2],axis=1))
    bend = wrapped(native_angles[:, 1] - base[:, 1])
    band = np.arctan2(6., np.maximum(spans, 1.))
    bend = np.sign(bend)*np.maximum(abs(bend)-band, 0.)
    gate = np.clip(abs(shared)/np.deg2rad(3),0,1)*confidence
    target = np.nan_to_num(np.column_stack([shared*confidence, bend*gate]))
    zero = np.zeros(n)
    eps = np.full(n,1.e-4)
    j = np.stack([wrapped(measure(project(moved(a,b)))-base)/eps[:,None]
                  for a,b in [(eps,zero),(zero,eps)]],axis=2)
    weights = np.array([1.,.27])
    # The unknowns are extra joint angles; these penalties do not filter the
    # original motion. A quiet prior returns the joint to its incoming pose.
    mat = sparse.block_diag(list(j*weights[None,:,None]),format='csr')
    eye = sparse.eye(n,format='csr')
    speed = sparse.kron((eye[1:]-eye[:-1])*fps*.045, sparse.eye(2))
    system = sparse.vstack([mat, sparse.eye(2*n)*.22, speed],format='csr')
    rhs = np.r_[(target*weights).ravel(),np.zeros(2*n+2*(n-1))]
    angles = lsqr(system,rhs,atol=1.e-9,btol=1.e-9)[0].reshape(n,2)
    angles = np.clip(angles,-np.deg2rad(12),np.deg2rad(12))
    return ray, angles


def apply(world, params, seed, ray, angles):
    poses = params['poses'].copy()
    translation = params['translation']
    for i, (lumbar, thorax) in enumerate(angles):
        if max(abs(lumbar), abs(thorax)) < 1.e-6:
            continue
        pose = poses[i]
        t = translation[i]
        original = world[i]
        for joint, angle in ((2,lumbar),(4,thorax)):
            actual = world_fk(pose,t,seed)
            correction = Rotation.from_rotvec(ray[i]*angle).as_matrix()
            set_world(pose,actual,joint,correction@actual[joint,:3,:3],seed)
        for arm, fore, wrist in ((13,14,15),(41,42,43)):
            actual = world_fk(pose,t,seed)
            prev = original[[arm,fore,wrist],:3,3]
            start = actual[arm,:3,3]
            elbow, tip = from_shoulder(*prev,start,original[arm,:3,2])
            for j, old, new in ((arm,prev[1]-prev[0],elbow-start),
                                (fore,prev[2]-prev[1],tip-elbow)):
                actual = world_fk(pose,t,seed)
                set_world(pose,actual,j,between(old,new)@original[j,:3,:3],seed)
            set_world(pose,world_fk(pose,t,seed),wrist,original[wrist,:3,:3],seed)
        # Preserve head orientation and avoid adding a false gaze change.
        actual = world_fk(pose,t,seed)
        neck = actual[5,:3,3]
        turn = Rotation.from_matrix(between(actual[7,:3,3]-neck,original[7,:3,3]-neck)).as_rotvec()
        turn *= min(1., np.deg2rad(10.)/max(np.linalg.norm(turn),1.e-10))
        set_world(pose,actual,5,Rotation.from_rotvec(turn).as_matrix()@actual[5,:3,:3],seed)
        set_world(pose,world_fk(pose,t,seed),7,original[7,:3,:3],seed)
    return poses
