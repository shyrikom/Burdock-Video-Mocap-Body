"""Recover camera heading when the body fit drifts away from a measured profile."""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .grip import set_world, world_fk


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw_axis(up):
    right = np.array([1., 0., 0.])-up*up[0]
    right /= np.linalg.norm(right)
    depth = np.cross(up, right)
    return lambda forward: np.arctan2(forward @ right, -forward @ depth)


def estimate(solved, prior, observations, focal, face_scale, up, fps):
    """Use compressed eye spacing and nose-to-ear direction to confirm a profile."""
    yaw = yaw_axis(up)
    current = yaw(solved[:, :3, 1])
    raw = yaw(prior[:, :3, 1])
    points = np.asarray([row['xy'][:5] for row in observations], dtype=float)
    scores = np.asarray([row['scores'][:5] for row in observations], dtype=float)
    ears = points[:, 3:5, 0]
    ear_index = np.argmax(scores[:, 3:5], axis=1)
    ear = ears[np.arange(len(ears)), ear_index]
    offset = points[:, 0, 0]-ear
    eye_span = abs(points[:, 2, 0]-points[:, 1, 0])
    size = focal*face_scale/np.maximum(prior[:, 2, 3], 1.e-4)
    agreement = np.sign(offset)*np.sin(raw)
    support = np.clip((abs(offset)/size-.24)/.30, 0., 1.)
    support *= np.clip((.70-eye_span/np.maximum(abs(offset), 1.))/.48, 0., 1.)
    support *= np.clip((agreement-.45)/.32, 0., 1.)
    support *= np.clip((np.minimum(scores[:, 0], scores[:, 3:5].max(1))-2.8)/1.2, 0., 1.)
    # Reject an ambiguous back-of-head cue. Weak, isolated profile evidence
    # must not pull a front-facing performance sideways.
    support *= np.clip((np.deg2rad(155)-abs(raw))/np.deg2rad(25), 0., 1.)
    support = np.nan_to_num(support)
    support[1:-1] *= np.maximum(support[:-2], support[2:]) > .12
    target = raw+support*.25*wrap(np.sign(offset)*np.pi/2-raw)
    discrepancy = abs(wrap(target-current))
    # A profile cue cannot accurately resolve a small yaw residual. Only use
    # this fallback for a sustained loss of heading in the supported solve.
    support *= np.clip((discrepancy-np.deg2rad(30))/np.deg2rad(18), 0., 1.)

    count = len(raw)
    identity = sparse.eye(count, format='csr')
    first = identity[1:]-identity[:-1]
    second = first[1:]-first[:-1]
    # Penalize speed changes in the correction, while following the underlying
    # 3D turn and the image cue even when the original movement is fast.
    regularizer = .40*(fps/30)**2*(first.T@first)+3.5*(fps/30)**4*(second.T@second)
    weights = 12.*support
    system = regularizer+sparse.diags(weights+.95-.80*support)
    change = spsolve(system.tocsc(), weights*wrap(target-current))
    return current, change, support


def apply(poses, translation, seed, world, correction, up):
    """Distribute heading over the neck while leaving all other chains intact."""
    result = poses.copy()
    for index in np.flatnonzero(abs(correction)>1.e-6):
        pose = result[index]
        position = translation[index]
        for joint, share in ((5, .18), (6, .40), (7, 1.)):
            turn = Rotation.from_rotvec(up*(share*correction[index])).as_matrix()
            set_world(pose, world_fk(pose, position, seed), joint,
                      turn@world[index, joint, :3, :3], seed)
    return result


def profile_witness(points, minimum):
    nose, eyes, ears = points[:,0,:2],points[:,1:3,:2],points[:,3:5,:2]
    ear = ears[np.arange(len(nose)),points[:,3:5,2].argmax(1)]
    eye_span = np.linalg.norm(eyes[:,0]-eyes[:,1],axis=1)
    direction = nose-ear
    profile = (abs(direction[:,0]) > 10) & (eye_span < .21*np.linalg.norm(direction,axis=1))
    profile &= points[:,:3,2].min(1) > minimum
    profile &= points[:,3:5,2].max(1) > minimum
    return profile, np.sign(direction[:,0])


def estimate_independent(world, observations, alternate, up, fps):
    """Corroborate a sustained upright profile with a second landmark detector."""
    from .automatic_support import runs

    points = np.asarray([row['xy'][:5] for row in observations])
    scores = np.asarray([row['scores'][:5] for row in observations])
    measured, sign = profile_witness(np.dstack((points,scores)),3.2)
    trusted, other_sign = profile_witness(alternate[:,:5],.67)
    head = world[:,7]
    yaw = yaw_axis(up)
    face = yaw(head[:,:3,1])
    target = wrap(yaw(-head[:,:3,3])+sign*np.pi/2)
    difference = wrap(target-face)
    trunk = world[:,4,:3,3]-world[:,1,:3,3]
    upright = (trunk@up) > .55*np.linalg.norm(trunk,axis=1)
    reliable = measured & trusted & (sign == other_sign) & upright & (abs(difference) < np.deg2rad(42))
    weight = np.zeros(len(face))
    for lo,hi in runs(reliable):
        if hi-lo < max(7,round(.44*fps)):
            continue
        index = np.arange(lo,hi)
        ramp = hi-index if lo == 0 else np.minimum(index-lo+1,hi-index)
        weight[lo:hi] = np.clip(ramp/max(2,round(.12*fps)),0.,1.)
    correction = gaussian_filter1d(np.clip(difference,-.49,.49)*weight,.9,mode='nearest')*weight
    magnitude = abs(correction)
    # Limit the added rotation as the face moves into or out of view.
    step = np.deg2rad(3.3)*30/fps
    for i in range(1,len(face)):
        magnitude[i] = min(magnitude[i],magnitude[i-1]+step)
    for i in range(len(face)-2,-1,-1):
        magnitude[i] = min(magnitude[i],magnitude[i+1]+step)
    return magnitude*np.sign(correction), weight
