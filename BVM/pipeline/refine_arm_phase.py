"""Reconcile wrist timing where independent tracks agree across repeated exposures."""

import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_phase import fit_change, phase_changes, repeated_exposures
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces


def refine(folder):
    exposure = archive(folder/'exposure_distance.npz')
    repeats = repeated_exposures(exposure['distance'])
    if not len(repeats):
        return {'status': 'no_repeated_exposure'}

    manifest = read(folder/'manifest.json')
    observations = read(folder/'observations.json')
    witness = archive(folder/'knee_sapiens.npz')
    params = archive(folder/'final_parameters.npz')
    frames = params['source_frames']
    if any(not np.array_equal(frames, grid) for grid in (
        exposure['source_frames'], witness['source_frames'], [row['frame'] for row in observations]
    )) or len(exposure['distance']) != len(frames)-1:
        raise ValueError('Wrist timing observations use different source frame grids.')

    geometry = archive(folder/'solved/geometry.npz')
    transforms = archive(folder/'solved/transforms.npz')
    native = archive(folder/'native_cache.npz')
    mesh = geometry['vertices_camera']
    world = transforms['transforms']
    skin_names = read(folder/'skin_joint_names.json')
    skin_weights = archive(folder/'skinning.npz')['weights']
    faces = torso_faces(np.asarray(read(folder/'topology.json')), skin_weights, skin_names)
    support = archive(folder/'support.npz')
    focal, fps = manifest['focal_px'], manifest['fps']
    center = np.asarray(manifest['image_size']) / 2
    xy = np.asarray([row['xy'] for row in observations])
    scores = np.asarray([row['scores'] for row in observations])
    torso = xy[:, [5, 6]].mean(1) - xy[:, [11, 12]].mean(1)
    size = np.nanmedian(np.linalg.norm(torso, axis=1))
    if not np.isfinite(size) or size < 30:
        return {'status': 'insufficient_actor_resolution'}

    events = []
    changed = np.zeros(len(frames), dtype=bool)
    for side, (wrist_id, witness_id) in enumerate(((9, 62), (10, 41))):
        label = ('Left', 'Right')[side]
        hand_joints = [i for i, name in enumerate(skin_names) if name.startswith(label+'Hand')]
        hand_points = np.flatnonzero(skin_weights[:, hand_joints].sum(1) > .75)
        if not len(hand_points):
            continue
        heights = mesh[:, hand_points] @ support['ground_normal'] - support['ground_offset']
        near_floor = heights.min(axis=1) < .035
        wrist = world[:, ARM_CHAINS[side][-1], :3, 3]
        projected = wrist[:, :2]*focal/wrist[:, 2:]+center
        track = np.column_stack((xy[:, wrist_id], scores[:, wrist_id]))
        for change in phase_changes(projected, track, witness['xyc'][:, witness_id], size, repeats):
            if near_floor[change['start']:change['stop']].any():
                continue
            fitted = fit_change(params, native, world, mesh, faces, (focal, center), side, change, fps)
            if fitted is None:
                continue
            trial, active, metrics = fitted
            indices = np.flatnonzero(active) + change['start']
            # The trial only writes the three arm bones, so left and right
            # corrections can share frames without overwriting each other.
            arm = np.asarray(ARM_CHAINS[side])-1
            params['poses'][np.ix_(indices, arm)] = trial[np.ix_(np.flatnonzero(active), arm)]
            changed[indices] = True
            events.append(dict(side=label.lower(), changed_frames=frames[indices].tolist(),
                               coordinates=np.array(['x', 'y'])[change['axes']].tolist(), **metrics))
    if not events:
        return {'status': 'no_corroborated_timing_change', 'repeat_frames': frames[repeats].tolist()}

    from mha_reference.paths import ENGINE
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0, str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE, params, native)
    vertices, joints, fitted = surface(runtime, params['poses'][changed], params['translation'][changed])
    before = forearm_inside_torso(world[changed], mesh[changed], faces, focal)
    after = forearm_inside_torso(fitted, vertices, faces, focal)
    soles = np.union1d(support['sole_left'], support['sole_right'])
    sole_shift = float(np.linalg.norm(vertices[:, soles] - mesh[changed][:, soles], axis=-1).max()*1000)
    normal, offset = support['ground_normal'], support['ground_offset']
    before_height = mesh[changed] @ normal - offset
    after_height = vertices @ normal - offset
    new_floor_penetration = np.any((after_height < -.01) & (after_height < before_height-.002))
    if np.any(after & ~before) or sole_shift > .1 or new_floor_penetration:
        return {'status': 'rejected_surface_change', 'max_sole_vertex_shift_mm': sole_shift}

    geometry['vertices_camera'][changed] = vertices
    geometry['joints_camera'][changed] = joints
    transforms['transforms'][changed] = fitted
    save_result(folder, params, geometry, transforms)
    return {'status': 'applied', 'repeat_frames': frames[repeats].tolist(), 'events': events,
            'max_sole_vertex_shift_mm': sole_shift}


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP', 'body')
    report = refine(folder)
    (folder/'arm_phase_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
