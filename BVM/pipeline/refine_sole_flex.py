"""Limit toe articulation for clips with a firm shoe sole."""

import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.automatic_support import runs
from reference_pose.contact import two_bone
from reference_pose.grip import set_world, world_fk
from reference_pose.knee_floor import LEG_CHAINS


def anchor_points(vertices, ids, normal):
    heights = np.median(vertices[:, ids] @ normal, axis=0)
    return ids[heights <= np.quantile(heights, .15)]


def angular_peak(matrix):
    return np.degrees(Rotation.from_matrix(matrix[1:] @ matrix[:-1].transpose(0, 2, 1)).magnitude()).max()


def refine(body):
    support = archive(body/'support.npz')
    params = archive(body/'final_parameters.npz')
    native = archive(body/'native_cache.npz')
    geometry = archive(body/'solved/geometry.npz')
    motion = archive(body/'solved/transforms.npz')
    fps = read(body/'manifest.json')['fps']
    n, floor = support['ground_normal'], float(support['ground_offset'])
    w, mesh = motion['transforms'], geometry['vertices_camera']
    rest = world_fk(np.tile(np.eye(3), (w.shape[1]-1,1,1)), np.zeros(3), native)
    transition = max(2, round(.14*fps))
    runtime = None
    report = []
    rejected = []
    for side, (hip,knee,foot) in enumerate(LEG_CHAINS):
        toe = foot+1
        label = ('left', 'right')[side]
        toe_ids, sole = support['toe_'+label], support['sole_'+label]
        if not len(toe_ids):
            continue
        neutral = rest[foot,:3,:3].T @ rest[toe,:3,:3]
        relative = w[:,foot,:3,:3] @ neutral @ w[:,toe,:3,:3].transpose(0,2,1)
        turn = Rotation.from_matrix(relative).as_rotvec()
        amplitude = np.linalg.norm(turn,axis=1)
        for lo, hi in runs(support['state'][:,side] == 1):
            if hi-lo < max(5, round(.15*fps)) or np.median(amplitude[lo:hi]) < np.deg2rad(48.):
                continue
            if runtime is None:
                sys.path.insert(0, str(ENGINE))
                from reference_pose.native_surface import decoder, save_result, surface
                runtime = decoder(ENGINE, params, native)
            keys = np.arange(lo,hi)
            blend = np.ones(len(keys))
            if lo:
                blend = np.minimum(blend, (keys-lo+1)/transition)
            if hi < len(w):
                blend = np.minimum(blend, (hi-keys)/transition)
            blend *= blend*(3-2*blend)
            fraction = blend*np.maximum(0, amplitude[keys]-np.deg2rad(35.))/np.maximum(amplitude[keys],1.e-8)
            rotations = Rotation.from_rotvec(turn[keys]*fraction[:,None]).as_matrix() @ w[keys,toe,:3,:3]
            poses, roots = params['poses'][keys].copy(), params['translation'][keys]
            for i, pose in enumerate(poses):
                set_world(pose, world_fk(pose,roots[i],native), toe, rotations[i], native)
            trial, _, _ = surface(runtime, poses, roots)
            original_vertices = mesh[keys]
            before = original_vertices[:,sole] @ n-floor
            after = trial[:,sole] @ n-floor
            old_pad, new_pad = [anchor_points(sample,toe_ids,n) for sample in (original_vertices,trial)]
            # Match the lowest toe patch in the floor plane while allowing the
            # ankle to move up to accommodate the shallower toe hinge.
            delta = original_vertices[:,old_pad].mean(1)-trial[:,new_pad].mean(1)
            delta -= (delta@n)[:,None]*n
            delta += (np.clip(before.min(1),.002,.007)-after.min(1))[:,None]*n
            target = w[keys,foot,:3,3]+delta
            for i, pose in enumerate(poses):
                old = w[keys[i]]
                upper, lower, _, _, _ = two_bone(
                    *old[[hip,knee,foot],:3,3], target[i], old[hip,:3,:3], old[knee,:3,:3])
                for j, rotation in ((hip,upper),(knee,lower),(foot,old[foot,:3,:3]),(toe,rotations[i])):
                    set_world(pose, world_fk(pose,roots[i],native), j, rotation, native)
            vertices, joints, fitted = surface(runtime,poses,roots)
            final = vertices[:,sole] @ n-floor
            opposite = support['sole_'+('right' if side == 0 else 'left')]
            other = float(np.linalg.norm(vertices[:,opposite]-mesh[keys][:,opposite],axis=-1).max())
            pad_drift = vertices[:,new_pad].mean(1)-original_vertices[:,old_pad].mean(1)
            pad_drift -= (pad_drift@n)[:,None]*n
            drift = float(np.linalg.norm(pad_drift,axis=1).max())
            ankle_error = float(np.linalg.norm(fitted[:,foot,:3,3]-target,axis=1).max())
            extent = slice(max(0,lo-1), min(len(w),hi+1))
            original = w[extent,knee,:3,:3]
            revised = original.copy()
            revised[lo-extent.start:hi-extent.start] = fitted[:,knee,:3,:3]
            before_step, new_step = angular_peak(original), angular_peak(revised)
            record = dict(side=label, frames=params['source_frames'][keys[[0,-1]]].tolist(),
                          flex_deg=[float(np.degrees(np.median(amplitude[keys]))),
                                    float(np.degrees(np.median(amplitude[keys]*(1-fraction))))],
                          pad_drift_mm=1000*drift, ankle_error_mm=1000*ankle_error,
                          other_sole_shift_mm=1000*other, knee_step_deg=[float(before_step), float(new_step)],
                          max_surface_gap_mm=float(final.min(1).max()*1000),
                          min_surface_gap_mm=float(final.min()*1000))
            if (final.min() < -.002 or final.min(1).max() > .012 or drift > .010 or other > .0002
                    or ankle_error > .002 or new_step-before_step > 5.*30./fps):
                rejected.append(record)
                continue
            params['poses'][keys] = poses
            mesh[keys], geometry['joints_camera'][keys], w[keys] = vertices, joints, fitted
            support['targets'][keys,side] = fitted[:,foot,:3,3]
            support['toe_rot'][keys,side] = fitted[:,toe,:3,:3]
            report.append(record)
    if report:
        save_result(body,params,geometry,motion)
        temp = body/'support.refined.npz'
        np.savez_compressed(temp,**support)
        os.replace(temp,body/'support.npz')
    return {'applied': report, 'rejected': rejected}


if __name__ == '__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    (body/'sole_flex_report.json').write_text(json.dumps(refine(body),indent=2),encoding='utf8')
