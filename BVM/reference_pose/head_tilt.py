"""Use visible profile geometry to constrain head pitch without changing heading."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .grip import set_world, world_fk
from .head_profile import wrap, yaw_axis


# Head surface around the ear rims on the native MID18056 SOMA topology.
EAR_VERTICES = [
    [14186, 5825, 5910, 5657, 704, 14143, 5743, 14101, 658, 5742, 5824, 656],
    [16448, 10290, 10375, 10122, 2908, 16405, 10208, 16363, 2862, 10207, 10289, 2860],
]


def ear_landmarks(seed_geometry):
    transform = seed_geometry['transforms'][7]
    vertices = seed_geometry['vertices_camera']
    if len(vertices) != 18056:
        raise ValueError('SOMA ear landmarks require the MID18056 mesh.')
    ears = vertices[EAR_VERTICES].mean(axis=1)
    return (ears-transform[:3, 3]) @ transform[:3, :3]


def directions(points):
    vectors = points[:, :2]-points[:, 2:3]
    return np.arctan2(vectors[..., 1], vectors[..., 0])


def estimate(world, seed, ear_local, observations, up, fps):
    head = world[:, 7]
    position = head[:, :3, 3]
    orientation = head[:, :3, :3]
    forward = orientation[:, :, 1]
    heading = yaw_axis(up)(forward)
    axes = np.cross(up, forward)
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1.e-8)

    points = np.asarray([[*row['xy'][:5], row['xy'][31]] for row in observations])
    scores = np.asarray([[*row['scores'][:5], row['scores'][31]] for row in observations])
    side = np.argmax(scores[:, 3:5], axis=1)
    rows = np.arange(len(head))
    selected = np.column_stack((np.zeros(len(head), dtype=int), side+1, side+3))
    image = points[rows[:, None], selected]
    visible = scores[rows[:, None], selected].min(axis=1)
    nose_to_ear = image[:, 0]-image[:, 2]
    span = abs(nose_to_ear[:, 0])
    eye_span = abs(points[:, 1, 0]-points[:, 2, 0])
    reliable_side = (np.sign(nose_to_ear[:, 0]) == np.sign(heading))
    reliable_side &= np.sign(orientation[:, 2, 2]) == (2*side-1)

    weight = np.clip((visible-3.5)/1.5, 0., 1.)
    weight *= np.clip((span-8.)/10., 0., 1.)
    weight *= np.clip((.65-eye_span/np.maximum(span, 1.))/.45, 0., 1.)
    weight *= np.clip((abs(heading)-np.deg2rad(40))/np.deg2rad(24), 0., 1.)
    weight *= np.clip((np.deg2rad(137)-abs(heading))/np.deg2rad(18), 0., 1.)
    weight *= reliable_side
    weight[1:-1] *= np.maximum(weight[:-2], weight[2:]) > .14

    local = np.stack((np.broadcast_to(seed['face_local'][0], position.shape),
                      seed['offsets'][10+side], ear_local[side],
                      np.broadcast_to(seed['face_local'][1], position.shape)), axis=1)

    def project(rotations):
        xyz = local @ rotations.transpose(0,2,1)+position[:, None]
        return xyz[..., :2]/np.maximum(xyz[..., 2:], 1.e-5)

    projected = project(orientation)
    initial = directions(projected)
    observed = directions(image)
    epsilon = np.deg2rad(4.)
    moved = Rotation.from_rotvec(axes*epsilon).as_matrix() @ orientation
    shifted = project(moved)
    sensitivity = wrap(directions(shifted)-initial)/epsilon
    residual = wrap(observed-initial)
    usable = (abs(sensitivity).min(axis=1)>.4) & (abs(residual).max(axis=1)<np.deg2rad(55))
    required = np.divide(residual, sensitivity, out=np.zeros_like(residual), where=abs(sensitivity)>.4)
    # Both the visible eye and the nose must request the same pitch change
    # relative to the visible ear. Use the smaller of the two changes.
    agrees = required[:, 0]*required[:, 1] > 0
    magnitude = abs(required).min(axis=1)
    target = np.sign(required[:, 0])*np.clip(magnitude-np.deg2rad(2.), 0., np.deg2rad(19.))
    weight *= usable & agrees
    weight *= np.clip(magnitude/np.deg2rad(7), 0., 1.)
    # The chin is a check on the ear-based change. If it is visible and
    # already follows the image, a displaced ear must not invent a large nod.
    def jaw_angle(landmarks):
        jaw = landmarks[:, -1]-landmarks[:, 0]
        return np.arctan2(jaw[:, 1], jaw[:, 0])

    jaw = jaw_angle(projected)
    jaw_rate = wrap(jaw_angle(shifted)-jaw)/epsilon
    jaw_error = wrap(jaw_angle(points)-jaw)
    jaw_span = np.linalg.norm(points[:, 5]-points[:, 0], axis=1)
    jaw_weight = np.clip((scores[:, 5]-3.2)/1.4, 0., 1.)*np.clip((jaw_span-9.)/9., 0., 1.)
    jaw_weight *= (abs(jaw_rate)>.4) & (abs(jaw_error)<np.deg2rad(45))
    jaw_limit = (np.deg2rad(3.)+np.maximum(0., jaw_error*np.sign(jaw_rate*target)))
    jaw_limit /= np.maximum(abs(jaw_rate), .4)
    target = (1.-jaw_weight)*target+jaw_weight*np.clip(target,-jaw_limit,jaw_limit)

    identity = sparse.eye(len(head), format='csr')
    velocity = identity[1:]-identity[:-1]
    acceleration = velocity[1:]-velocity[:-1]
    rate = fps/30
    smoothing = .30*rate**2*(velocity.T@velocity)+1.45*rate**4*(acceleration.T@acceleration)
    system = sparse.diags(8.*weight+.65)+smoothing
    correction = spsolve(system.tocsc(), 8.*weight*target)
    after = Rotation.from_rotvec(axes*correction[:, None]).as_matrix() @ orientation
    return axes, correction, weight, np.rad2deg(abs(residual)), np.rad2deg(abs(wrap(observed-directions(project(after)))))


def apply(poses, translation, seed, world, axes, correction):
    result = poses.copy()
    for i in np.flatnonzero(abs(correction)>1.e-6):
        pose = result[i]
        for joint, share in ((6, .16), (7, 1.)):
            turn = Rotation.from_rotvec(axes[i]*(share*correction[i])).as_matrix()
            set_world(pose, world_fk(pose, translation[i], seed), joint,
                      turn@world[i, joint, :3, :3], seed)
    return result
