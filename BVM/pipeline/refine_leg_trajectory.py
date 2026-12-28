"""Fit rigid knee and ankle trajectories around established foot contacts."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import lil_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from reference_pose.frame_fit import fit_frames
from pipeline.refine_limb_depth import archive, read, world_rotations
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


LEG_CHAINS = ((68, 69, 70), (73, 74, 75))


def jump_sizes(points):
    relative = points[:, 1:] - points[:, :1]
    return np.linalg.norm(np.diff(relative, n=2, axis=0), axis=-1)


def fit(points, observations, to_camera, fixed, focal, center, fps, normal, allowance, emphasize):
    hip, knee, foot = points.transpose(1, 0, 2)
    length_upper = np.linalg.norm(knee-hip, axis=1)
    length_lower = np.linalg.norm(foot-knee, axis=1)
    min_length = abs(length_upper-length_lower)+.003
    max_length = length_upper+length_lower-.001
    fps_scale = (30./fps)**2
    pixels = np.clip(focal*.0035, 2., 6.)
    initial_jumps = jump_sizes(points)
    if initial_jumps.max() < .057*fps_scale:
        return ()
    # Concentrate the continuity constraint on isolated peaks, including the
    # frame where the foot switches from free motion to a fixed contact.
    sensitivity = np.clip(initial_jumps / (.055*fps_scale), 1., 3.5) if emphasize else np.ones_like(initial_jumps)
    relative_sigma = (.022 if emphasize else .020)*fps_scale

    def screen(points):
        return project(np.einsum('nki,nij->nkj', points, to_camera), focal, center)

    initial = screen(points[:, 1:])
    weight = np.clip((observations[..., 2]-.50)/.37, 0., 1.)
    target = observations[..., :2]
    # Put less weight on unsupported observations that jump away from their
    # neighbouring detections. A real reversal must still agree with the image.
    image_jump = np.linalg.norm(np.diff(target, n=2, axis=0), axis=-1)
    weight[1:-1] *= np.clip((6.*pixels)/(image_jump+1.), .16, 1.)

    def evaluate(flat):
        values = flat.reshape(-1, 2, 3)
        end = foot + values[:, 1]*(~fixed[:, None])
        offset = end - hip
        direction = unit(offset)
        distance = np.linalg.norm(offset, axis=1)
        clamped = np.clip(distance, min_length, max_length)
        distance = np.where(fixed, distance, clamped)
        end = hip + direction*distance[:, None]
        along = (length_upper**2 - length_lower**2 + distance**2)/(2.*distance)
        radius = np.sqrt(np.maximum(length_upper**2 - along**2, 0.))
        aim = knee + values[:, 0] - hip
        radial = unit(aim - (aim*direction).sum(1)[:, None]*direction)
        mid = hip + along[:, None]*direction + radius[:, None]*radial
        return np.stack([hip, mid, end], axis=1)

    def residual(flat):
        new = evaluate(flat)
        image = (screen(new[:, 1:])-target)/pixels
        prior_image = (screen(new[:, 1:])-initial)/(pixels*2.7)
        # Downweight foreshortened outliers without replacing either limb's
        # image position with the other side.
        observed = 1.7*image*np.sqrt(weight[..., None])/np.sqrt(1.+(image/4.)**2)
        correction = (new[:, 1:]-points[:, 1:])/.115
        relative = new[:, 1:]-new[:, :1]
        movement = sensitivity[..., None]*np.diff(relative, n=2, axis=0)/relative_sigma
        absolute_knee = float(emphasize)*np.diff(new[:,1], n=2, axis=0)/(.035*fps_scale)
        height = (new[:, 2]-foot)@normal
        floor = np.maximum(-height-allowance, 0.)/.005
        return np.r_[observed.ravel(), prior_image.ravel(), correction.ravel(),
                     flat/.29, floor, movement.ravel(), absolute_knee.ravel()]

    count = len(hip)
    pattern = lil_matrix((21*count + 9*(count-2), 6*count), dtype=np.int8)
    offset = 0
    for width in (4, 4, 6, 6, 1):
        for i in range(count):
            pattern[offset+i*width:offset+(i+1)*width, i*6:(i+1)*6] = 1
        offset += count*width
    absolute_offset = offset+6*(count-2)
    for i in range(count-2):
        pattern[offset+i*6:offset+(i+1)*6, i*6:(i+3)*6] = 1
        pattern[absolute_offset+i*3:absolute_offset+(i+1)*3, i*6:(i+3)*6] = 1
    result = fit_frames(residual, np.zeros(count*6), jac_sparsity=pattern.tocsr(),
                           bounds=(-.26, .26), max_nfev=60, ftol=.0001)
    return [evaluate(influence*result.x) for influence in (1., .8, .6, .4, .25)]


def refine(folder, evidence):
    motion = archive(folder/'solved/transforms.npz')
    params = archive(folder/'final_parameters.npz')
    native = archive(folder/'native_cache.npz')
    shape = archive(folder/'solved/geometry.npz')
    support = archive(folder/'support.npz')
    retained = archive(evidence)
    frames = params['source_frames']
    if len(frames) < 5 or not np.array_equal(frames, retained['source_frames']):
        return {'applied': []}
    world = motion['transforms']
    manifest = read(folder/'manifest.json')
    focal = manifest['focal_px']
    center = np.asarray(manifest['image_size'])/2.
    to_camera = np.broadcast_to(np.eye(3), (len(frames), 3, 3))
    if (folder/'pan_camera.npz').is_file():
        to_camera = archive(folder/'pan_camera.npz')['to_common']
    normal, plane = support['ground_normal'], support['ground_offset']
    mesh = shape['vertices_camera']
    poses = params['poses'].copy()
    positions = params['translation']
    protected = folder/'shoe_visibility_report.json'
    shoes = read(protected)['applied'] if protected.is_file() else []
    report, rejected = [], []
    runtime = None
    for side, (chain, witness, label) in enumerate(zip(LEG_CHAINS, ((11,13),(12,14)), ('left','right'))):
        points = world[..., :3, 3][:, chain].astype(float)
        pixels = retained['xyc'][:, witness]
        sole = support['sole_'+label]
        existing = support['state'][:, side] != 0
        fixed = existing.copy()
        for shoe in shoes:
            if shoe['side'] == side:
                fixed |= (frames >= shoe['first']) & (frames <= shoe['last'])
        clearance = (mesh[:, sole]@normal-plane).min(1)
        before = jump_sizes(points)
        if before.max() < .057*(30./manifest['fps'])**2:
            continue
        candidates = (candidate for emphasize in (True, False)
                      for candidate in fit(points, pixels, to_camera, fixed, focal, center,
                                           manifest['fps'], normal, np.maximum(clearance-.005, 0.), emphasize))

        def errors(path):
            return np.linalg.norm(project(np.einsum('nki,nij->nkj', path[:,1:],to_camera),focal,center)
                                  - pixels[...,:2], axis=2)

        before_px = errors(points)
        reliable = pixels[..., 2] > .78
        for candidate in candidates:
            after = jump_sizes(candidate)
            if (after.max() >= .92*before.max()
                    or np.quantile(after[:,0], .9) > 1.01*np.quantile(before[:,0], .9)
                    or after[:,0].max() > 1.10*before[:,0].max()):
                continue
            after_px = errors(candidate)
            if reliable.any() and np.median(after_px[reliable]) > np.median(before_px[reliable])+1.2:
                continue
            proposed = world_rotations(poses, positions, native, world, chain, candidate, True)
            if runtime is None:
                sys.path.insert(0, str(ENGINE))
                from reference_pose.native_surface import decoder, save_result, surface
                runtime = decoder(ENGINE, params, native)
            vertices, joints, fitted = surface(runtime, proposed, positions)
            slip = np.linalg.norm(vertices[existing][:,sole]-mesh[existing][:,sole],axis=-1)
            planted = (mesh[existing][:,sole]@normal-plane) < .016
            contact_shift = float(slip[planted].max(initial=0.))
            new_gap = (vertices[:,sole]@normal-plane).min(1)
            added_penetration = float((np.minimum(clearance,0.)-new_gap).max(initial=0.))
            if contact_shift > .001 or added_penetration > .004:
                continue
            poses = proposed
            report.append(dict(side=label, knee_peak_mm=[float(a[:,0].max()*1000) for a in (before,after)],
                               knee_p90_mm=[float(np.quantile(a[:,0],.9)*1000) for a in (before,after)],
                               ankle_peak_mm=[float(a[:,1].max()*1000) for a in (before,after)],
                               image_px=[float(np.median(a[reliable])) for a in (before_px,after_px)] if reliable.any() else [],
                               support_shift_mm=contact_shift*1000, added_penetration_mm=added_penetration*1000,
                               fixed_frames=frames[fixed].tolist()))
            break
        else:
            rejected.append(label)
    if not report:
        return {'applied': [], 'rejected':rejected}
    vertices, joints, fitted = surface(runtime, poses, positions)
    params['poses'] = poses
    shape['vertices_camera'], shape['joints_camera'] = vertices, joints
    motion['transforms'] = fitted
    save_result(folder, params, shape, motion)
    return {'applied': report, 'rejected':rejected}


if __name__ == '__main__':
    folder, evidence = map(Path, sys.argv[1:])
    (folder/'leg_trajectory_report.json').write_text(json.dumps(refine(folder, evidence),indent=2),encoding='utf8')
