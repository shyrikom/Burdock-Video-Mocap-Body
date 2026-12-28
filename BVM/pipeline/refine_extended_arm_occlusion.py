"""Recover longer self-occlusions with visible boundaries and a source silhouette."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.refine_arm_reappearance import archive, read
from reference_pose import arm_occlusion_tail
from reference_pose.arm_reappearance import angular_steps, bridge, wrist_seam, wrist_step
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces, torso_occlusion
from reference_pose.automatic_support import runs


def sources(body):
    params = archive(body/'final_parameters.npz')
    transforms = archive(body/'solved/transforms.npz')
    geometry = archive(body/'solved/geometry.npz')
    native = archive(body/'native_cache.npz')
    faces = torso_faces(np.asarray(read(body/'topology.json')), archive(body/'skinning.npz')['weights'],
                       read(body/'skin_joint_names.json'))
    return params, transforms, geometry, native, faces


def prepare(body):
    params, transforms, geometry, native, faces = sources(body)
    manifest = read(body/'manifest.json')
    focal, fps = manifest['focal_px'], manifest['fps']
    obs = read(body/'observations.json')
    if not np.array_equal(params['source_frames'], [row['frame'] for row in obs]):
        raise ValueError('The observed and evaluated source frames differ.')
    points = np.asarray([row['xy'] for row in obs])
    scores = np.asarray([row['scores'] for row in obs])
    support = archive(body/'support.npz')
    world, mesh = transforms['transforms'], geometry['vertices_camera']
    position = world[..., :3,3]
    clearance = position@support['ground_normal']-support['ground_offset']
    weights = archive(body/'skinning.npz')['weights']
    names = read(body/'skin_joint_names.json')
    surface_support = []
    for prefix in ('LeftHand', 'RightHand'):
        hand = weights[:,[i for i, name in enumerate(names) if name.startswith(prefix)]].sum(axis=1) > .75
        surface_support.append((mesh[:,hand]@support['ground_normal']-support['ground_offset']).min(axis=1) < .028)
    torso = np.linalg.norm(points[:, [5,6]].mean(1)-points[:, [11,12]].mean(1),axis=1)
    center = np.asarray(manifest['image_size'])/2
    poses = params['poses'].copy()
    events = []
    for side, chain in enumerate(ARM_CHAINS):
        blocked = torso_occlusion(position[:,chain[1:]],mesh,faces,focal)[0]
        wrist_scores = scores[:,9+side]
        observed = ~blocked[:,1] & (wrist_scores >= 3.7) & (scores[:,7+side] >= 3.5)
        visible_elbow = ~blocked[:,0] & (scores[:,7+side] >= 4.)
        for lo, hi in runs(blocked[:,1]):
            if lo == 0 or hi == len(world) or not .20*fps <= hi-lo <= .88*fps:
                continue
            extended = hi-lo > .55*fps
            if extended and not (observed[lo-1] and observed[hi]):
                continue
            if wrist_scores[lo-1] < 2.5 or wrist_scores[hi] < 3.7:
                continue
            if ((wrist_scores[lo:hi] < 3.3).mean() < .7 or clearance[lo-1:hi+1,chain[-1]].min() < .11
                    or surface_support[side][lo:hi].any()):
                continue
            window = slice(lo-1,hi+1)
            original = world[window]
            old_step = wrist_step(original,chain[-1],focal)
            if old_step < .085*np.median(torso[window]):
                continue
            start, end = max(0, lo-2), min(len(world), hi+2)
            incoming = world[start:end].copy()
            seam_before = wrist_seam(incoming, chain[-1], focal)
            shape_scale = max(1., np.median(torso[window]))
            old_angle = angular_steps(original,chain).max()
            before = forearm_inside_torso(original,mesh[window],faces,focal)[:,side]
            accepted = None
            for influence in (1., .5, 0.):
                trial, fitted = bridge(poses, params['translation'], native, world, chain, visible_elbow,
                                       lo-1, hi, 1., observed, influence)
                new_step = wrist_step(fitted,chain[-1],focal)
                new_angle = angular_steps(fitted,chain).max()
                if new_step > .74*old_step or new_angle > old_angle:
                    continue
                after = forearm_inside_torso(fitted,mesh[window],faces,focal)[:,side]
                if np.any(after & ~before):
                    continue
                if extended and not torso_occlusion(fitted[1:-1,chain[-1],:3,3],mesh[lo:hi],faces,focal)[0].all():
                    continue
                candidate = incoming.copy()
                candidate[lo-start:hi-start] = fitted[1:-1]
                seam = wrist_seam(candidate, chain[-1], focal)
                if influence and seam > seam_before+.015*shape_scale:
                    continue
                merit = seam+.45*new_step
                if accepted is None or merit < accepted[0]:
                    accepted = merit, trial, fitted, new_step, new_angle, seam, influence
            if accepted is None:
                continue
            _, trial, fitted, new_step, new_angle, seam, influence = accepted
            wrist = fitted[1:-1,chain[-1],:3,3]
            pixels = wrist[:,:2]*focal/wrist[:,2:]+center
            arm = np.asarray(chain)-1
            poses[np.ix_(np.arange(lo,hi),arm)] = trial[:,arm]
            events.append(dict(side=side,start=int(lo),stop=int(hi),projected_wrist=pixels.tolist(),
                               visible_anchor_frames=params['source_frames'][[lo-1,hi]].tolist(),
                               boundary_velocity_weight=influence, seam_acceleration_px=[seam_before,seam],
                               wrist_step_px=[old_step,new_step],angular_step_deg=[float(old_angle),float(new_angle)]))
    if events:
        np.savez_compressed(body/'extended_arm_candidates.npz',poses=poses,source_frames=params['source_frames'])
    terminal = [event for event in arm_occlusion_tail.terminal_candidates(world, points, scores, focal, center, torso, fps)
                if (clearance[event['start']:, ARM_CHAINS[event['side']][-1]].min() >= .095
                    and not surface_support[event['side']][event['start']:].any())]
    indices = sorted({i for event in events+terminal for i in range(event['start'],event['stop'])})
    return dict(events=events,terminal=terminal,indices=indices)


def refine(body, masks_dir):
    from mha_reference.image_io import read_image
    report = read(body/'extended_arm_request.json')
    if not report['indices']:
        return {'applied': []}
    params, transforms, geometry, native, faces = sources(body)
    frames = params['source_frames']
    if report['events']:
        candidate = archive(body/'extended_arm_candidates.npz')
        if not np.array_equal(frames,candidate['source_frames']):
            raise ValueError('The hidden-arm candidate belongs to a different source range.')
    masks = {i: read_image(masks_dir/f'{i:04d}.png')
             for i in report['indices'] if (masks_dir/f'{i:04d}.png').is_file()}
    poses = params['poses'].copy()
    changed = np.zeros(len(poses),dtype=bool)
    accepted = []
    for event in report['events']:
        lo, hi = event['start'], event['stop']
        pixels = np.rint(event['projected_wrist']).astype(int)
        for i,(x,y) in zip(range(lo,hi),pixels):
            mask = masks.get(i)
            if mask is None or not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y,x,0]):
                break
        else:
            arm = np.asarray(ARM_CHAINS[event['side']])-1
            poses[lo:hi,arm] = candidate['poses'][lo:hi,arm]
            changed[lo:hi] = True
            accepted.append(dict(event,source_frames=frames[lo:hi].tolist()))
    world, mesh = transforms['transforms'], geometry['vertices_camera']
    manifest = read(body/'manifest.json')
    focal, fps = manifest['focal_px'], manifest['fps']
    landmark_file = masks_dir/'landmarks.npz'
    if report.get('terminal') and landmark_file.is_file():
        landmarks = archive(landmark_file)['landmarks']
        observations = read(body/'observations.json')
        points = np.asarray([row['xy'] for row in observations])
        scores = np.asarray([row['scores'] for row in observations])
        torso = np.linalg.norm(points[:, [5,6]].mean(1)-points[:, [11,12]].mean(1), axis=1)
        camera = focal, np.asarray(manifest['image_size'])/2
        for event in report['terminal']:
            if changed[event['impulse']:event['stop']].any():
                continue
            fit = arm_occlusion_tail.fit(event, params, native, world, mesh, faces, camera,
                                         points, scores, torso, fps, masks, landmarks)
            if fit is None:
                continue
            indices, trial, statistics = fit
            if changed[indices].any():
                continue
            arm = np.asarray(ARM_CHAINS[event['side']])-1
            poses[np.ix_(indices, arm)] = trial[:, arm]
            changed[indices] = True
            accepted.append(dict(event, **statistics, source_frames=frames[indices].tolist(),
                                 method='Silhouette-constrained terminal occlusion'))
    if not accepted:
        return dict(applied=[],reason='source_silhouette_disagrees')

    from mha_reference.paths import ENGINE
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE,params,native)
    vertices,joints,fitted = surface(runtime,poses[changed],params['translation'][changed])
    support = archive(body/'support.npz')
    previous = forearm_inside_torso(world[changed],mesh[changed],faces,focal)
    corrected = forearm_inside_torso(fitted,vertices,faces,focal)
    soles = np.union1d(support['sole_left'],support['sole_right'])
    sole_shift = float(np.linalg.norm(vertices[:,soles]-mesh[changed][:,soles],axis=-1).max()*1000)
    if np.any(corrected & ~previous) or sole_shift > .1:
        return dict(applied=[],reason='surface_clearance_failed',max_sole_shift_mm=sole_shift)
    params['poses'] = poses
    mesh[changed] = vertices
    world[changed] = fitted
    geometry['joints_camera'][changed] = joints
    save_result(body,params,geometry,transforms)
    return dict(applied=accepted,max_sole_shift_mm=sole_shift)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--masks',type=Path)
    args = parser.parse_args()
    job = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report = refine(job,args.masks) if args.masks else prepare(job)
    name = 'extended_arm_report.json' if args.masks else 'extended_arm_request.json'
    (job/name).write_text(json.dumps(report,indent=2),encoding='utf8')
