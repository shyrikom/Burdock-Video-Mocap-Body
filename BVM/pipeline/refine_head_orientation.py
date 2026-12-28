"""Recover head orientation from visible facial geometry over time."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from reference_pose.grip import set_world, world_fk
from reference_pose.head_tilt import ear_landmarks


def estimate(head, local, primary, alternate, focal, fps):
    """Fit facial directions with a clip-wide scale and a free image origin.

    The face position can be biased by neck proportions. Fitting relative
    landmark positions lets the solver distinguish that bias from yaw and pitch.
    """
    scores = np.clip((alternate[..., 2] - .56) / .33, 0., 1.)
    eye_span = np.linalg.norm(alternate[:, 1, :2] - alternate[:, 2, :2], axis=1)
    # The far ear in profile is often hallucinated through the head. Prefer
    # the ear farther from the nose in the image if the eyes overlap.
    ears = np.linalg.norm(alternate[:, 3:5, :2] - alternate[:, :1, :2], axis=2)
    size = np.maximum(eye_span, .64 * ears.max(1))
    profile = eye_span < .45 * ears.max(1)
    far = np.argmin(scores[:, 3:5] + .15*ears / np.maximum(ears.max(1, keepdims=True), 1.), axis=1)
    scores[np.flatnonzero(profile), 3 + far[profile]] *= .08
    scores[np.flatnonzero(profile), 1 + far[profile]] *= .18
    agreement = np.linalg.norm(primary[:, :5, :2] - alternate[:, :5, :2], axis=2)
    scores[:, 3:5] *= np.clip((.8 * size[:, None] + 7. - agreement[:, 3:]) / 8., .1, 1.)
    scores *= np.array([2.3, 1., 1., 1., 1., .45])
    # If the face points are small or under motion blur, carry the motion
    # from the nearest reliable frames. Hair and masks can corrupt the chin.
    weights = np.clip((np.minimum(scores[:,0], scores[:,1:3].max(1)) - .35) / .6, 0., 1.)
    weights *= np.clip((size - 4.) / 8., 0., 1.)
    basis = head[:, :3, :3]
    center = head[:, :3, 3]

    def vectors(points, weight):
        return points - (points * weight[:, None]).sum(0) / weight.sum()

    changes = np.zeros((len(head), 3))
    gains = np.zeros(len(head))
    for i in np.flatnonzero(weights > .1):
        weight = scores[i]
        spread = max(13., size[i])
        target = vectors(alternate[i, :, :2], weight) / spread

        def residual(delta, scale):
            rotation = Rotation.from_rotvec(delta).as_matrix() @ basis[i]
            points = local @ rotation.T + center[i]
            projected = points[:, :2] * focal / points[:, 2:]
            return np.sqrt(weight)[:, None] * (scale * vectors(projected, weight) / spread - target)

        def objective(x):
            return np.r_[residual(x[:3], x[3]).ravel(), .14*x[:3], .28*(x[3]-1.)]

        result = least_squares(objective, [0., 0., 0., 1.],
                               bounds=([-.8]*3 + [.74], [.8]*3 + [1.30]),
                               loss='soft_l1', f_scale=.28, max_nfev=22)
        before = np.linalg.norm(residual(np.zeros(3), result.x[3]))
        after = np.linalg.norm(residual(result.x[:3], result.x[3]))
        if before > .12 and after < .87*before:
            changes[i] = result.x[:3]
            gains[i] = weights[i] * np.clip((before-after)/.22, .25, 1.)

    count = len(head)
    curvature = diags([1., -2., 1.], [0, 1, 2], shape=(count-2, count), format='csr')
    system = diags(gains + .075) + 2.2*(fps/30.)**4*(curvature.T @ curvature)
    changes = spsolve(system.tocsc(), gains[:, None]*changes)
    return changes, gains


def refine(folder, evidence, recheck=False):
    motion = archive(folder/'solved/transforms.npz')
    params = archive(folder/'final_parameters.npz')
    if recheck and params.get('face_direction_rechecked',False):
        return {'applied': [], 'reason': 'already_checked'}
    native = archive(folder/'native_cache.npz')
    template = archive(folder/'seed_geometry.npz')
    frames = params['source_frames']
    observations = read(folder/'observations.json')
    tracks = archive(evidence)
    if (len(frames) < 5 or not np.array_equal(frames, tracks['source_frames'])
            or not np.array_equal(frames, [row['frame'] for row in observations])):
        return {'applied': []}
    manifest = read(folder/'manifest.json')
    primary = np.dstack(([row['xy'] for row in observations], [row['scores'] for row in observations]))
    local = np.vstack([native['face_local'][0], native['offsets'][[10, 11]],
                       ear_landmarks(template), native['face_local'][1]])
    local[1:3, 1] += .010  # Eyes are observed on the surface, not at the eyeball pivots.
    world = motion['transforms']
    correction, confidence = estimate(world[:, 7], local, primary, tracks['xyc'][:, [0,1,2,3,4,77]],
                                       manifest['focal_px'], manifest['fps'])
    if recheck:
        face = tracks['xyc'][:,:5]
        # An independently visible face may still disagree after the neck
        # and torso solves, especially when an actor turns toward the lens.
        disagreement = np.linalg.norm((face[:,1:,:2]-face[:,:1,:2]) -
                                      (primary[:,1:5,:2]-primary[:,:1,:2]),axis=2)
        consistent = (np.median(disagreement,axis=1) < .009*manifest['image_size'][0])
        supported = consistent & (confidence>.30)
        if np.count_nonzero(supported & (np.linalg.norm(correction,axis=1)>.15))<3:
            return {'applied': []}
        from scipy.ndimage import gaussian_filter1d
        correction *= gaussian_filter1d(supported.astype(float),max(.6,manifest['fps']*.03),mode='nearest')[:,None]
    changed = np.flatnonzero(np.linalg.norm(correction, axis=1) > np.deg2rad(1.5))
    if not len(changed):
        return {'applied': []}
    poses = params['poses'].copy()
    positions = params['translation']
    for i in changed:
        for joint, share in ((6, .25), (7, 1.)):
            rotation = Rotation.from_rotvec(share*correction[i]).as_matrix() @ world[i, joint, :3, :3]
            set_world(poses[i], world_fk(poses[i], positions[i], native), joint, rotation, native)
    sys.path.insert(0, str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE, params, native)
    shape = archive(folder/'solved/geometry.npz')
    vertices, joints, fitted = surface(runtime, poses[changed], positions[changed])
    fixed = [1, 4, 12, 15, 40, 43, 68, 69, 70, 71, 73, 74, 75, 76]
    drift = np.linalg.norm(fitted[:, fixed, :3, 3] - world[changed][:, fixed, :3, 3], axis=2).max()
    if drift > .0001:
        return {'applied': [], 'reason': 'body_or_contact_changed'}
    if recheck:
        def face_error(head):
            points=local[:5]@head[:,:3,:3].transpose(0,2,1)+head[:,None,:3,3]
            screen=points[:,:,:2]*manifest['focal_px']/points[:,:,2:]
            directions=screen[:,1:]-screen[:,:1]
            return np.linalg.norm(directions-(face[changed,1:,:2]-face[changed,:1,:2]),axis=2)
        mask=supported[changed]
        error=[float(face_error(head)[mask].mean()) for head in (world[changed,7], fitted[:,7])]
        if not np.isfinite(error).all() or error[1]>.90*error[0]:
            return {'applied': [], 'relative_face_px':error}
    if recheck:
        params['face_direction_rechecked']=np.asarray(True)
    params['poses'] = poses
    shape['vertices_camera'][changed], shape['joints_camera'][changed] = vertices, joints
    world[changed] = fitted
    save_result(folder, params, shape, motion)
    radians = np.linalg.norm(correction, axis=1)
    return dict(applied=frames[changed].tolist(), witnessed=int((confidence > 0).sum()),
                max_correction_deg=float(np.rad2deg(radians.max())),
                fixed_body_drift_mm=float(drift*1000))


if __name__ == '__main__':
    folder, evidence = map(Path, sys.argv[1:3])
    recheck = '--recheck' in sys.argv[3:]
    report = refine(folder, evidence, recheck)
    (folder/('final_face_report.json' if recheck else 'head_orientation_report.json')).write_text(json.dumps(report, indent=2), encoding='utf8')
