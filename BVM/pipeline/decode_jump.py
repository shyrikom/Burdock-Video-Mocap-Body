"""Decode a fitted SOMA pose and check clearance using the posed sole mesh."""
import argparse
import json
import os
from pathlib import Path
import sys


def decode_job(folder, *, isolated_scope=None, runtimes=None, check_cancel=lambda: None):
    import numpy as np
    import torch
    from mha_reference.paths import ENGINE
    if str(ENGINE) not in sys.path:
        sys.path.insert(0,str(ENGINE))
    from reference_pose.automatic_support import runs
    from reference_pose.contact import between, two_bone
    from reference_pose.grip import set_world, world_fk
    from reference_pose.image_support import fit_root
    from reference_pose.native_surface import decoder, surface
    from reference_pose.pelvis_turn import anchored_knee

    output = folder/'solved'
    output.mkdir(exist_ok=True)
    with np.load(folder/'support_parameters.npz') as params:
        p = dict(params)
    with np.load(folder/'native_cache.npz') as native:
        d = dict(native)
    with np.load(folder/'support.npz') as support:
        s = dict(support)
    normal = s['ground_normal']
    floor = float(s['ground_offset'])
    targets = s['targets'].copy()
    frame_count = len(p['poses'])
    soles = (s['sole_left'], s['sole_right'])
    scope = None
    if isolated_scope:
        with np.load(isolated_scope) as repair:
            if not np.array_equal(repair['source_frames'], p['source_frames']):
                raise ValueError('Sole repair uses a different source grid')
            scope = repair['enabled'].astype(bool)
        if scope.shape != (frame_count, 2) or not scope.any():
            raise ValueError('Expected a nonempty two-foot repair scope')
        targets = s.get('targets_final', s['targets']).copy()

    def fit_leg(index, side, target):
        hip, knee, ankle, toe = ((68,69,70,71), (73,74,75,76))[side]
        pose = p['poses'][index]
        translation = p['translation'][index]
        world = world_fk(pose, translation, d)
        reach = np.linalg.norm(d['offsets'][knee])+np.linalg.norm(d['offsets'][ankle])-.0005
        if np.linalg.norm(target-world[hip,:3,3]) > reach:
            raise ValueError('Skinned surface goal exceeds the solved leg reach')
        upper, lower, _, _, _ = two_bone(*world[[hip,knee,ankle],:3,3], target,
                                         world[hip,:3,:3], world[knee,:3,:3])
        orientations = (upper, lower, s['foot_rot'][index,side], s['toe_rot'][index,side])
        for joint, rotation in zip((hip,knee,ankle,toe), orientations):
            set_world(pose, world, joint, rotation, d)
            world = world_fk(pose, translation, d)

    def repair_sole(frame, side, amount):
        chain = np.arange(68+5*side, 72+5*side)
        pose, translation = p['poses'][frame], p['translation'][frame]
        original = world_fk(pose, translation, d)
        hip, knee, ankle = original[chain[:3],:3,3]
        lifted = ankle+amount*normal
        center, reach = anchored_knee(ankle,knee,hip,lifted)
        if reach > 1e-6:
            raise ValueError('A local sole repair exceeds the original leg reach')
        rotations = (between(knee-hip,center-hip), between(ankle-knee,lifted-center),
                     np.eye(3), np.eye(3))
        for joint, rotation in zip(chain, rotations):
            set_world(pose, world_fk(pose,translation,d), joint, rotation@original[joint,:3,:3], d)
        targets[frame,side] = lifted

    # All clearance passes in one worker share the exact prepared identity.
    # A different scale, identity or procedural reference gets its own decoder.
    key = (str(d.get('procedural_reference','legacy_pose021')),
           *((p[name].dtype.str,p[name].shape,p[name].tobytes()) for name in ('identity','scales')))
    runtime = runtimes.get(key) if runtimes is not None else None
    if runtime is None:
        runtime = decoder(ENGINE,p,d)
        if runtimes is not None:
            runtimes[key] = runtime

    correction_passes = []
    with torch.inference_mode():
        for iteration in range(4):
            check_cancel()
            vertices,joints,world = surface(runtime,p['poses'],p['translation'],check_cancel)
            heights = np.stack([np.min(vertices[:,indices]@normal,axis=1)-floor
                                for indices in soles],axis=1)
            penetration = np.maximum(.0015-heights,0)
            print('NATIVE SOLE CHECK',iteration,'min_mm',heights.min(0)*1000,flush=True)
            if np.max(penetration) < .0002:
                break
            if iteration == 3:
                raise RuntimeError('Native foot contact did not converge')
            if scope is not None:
                if np.any(penetration[~scope] >= .0002):
                    raise ValueError('A pose outside the isolated sole repair scope changed')
                extra = np.where(scope&(penetration>=.0002),penetration+.00024,0.)
                if extra.max() > .002:
                    raise ValueError('Isolated sole repair requires more than 2 mm of clearance')
                correction_passes.append(extra)
                for frame,side in np.argwhere(extra>0.):
                    repair_sole(frame,side,extra[frame,side])
                continue
            # A planted interval uses a single lift to avoid frame-to-frame jitter.
            for side in range(2):
                for lo,hi in runs(s['state'][:,side]==3):
                    penetration[lo:hi,side] = np.max(penetration[lo:hi,side])
            correction_passes.append(penetration.copy())
            for frame in range(frame_count):
                for side in range(2):
                    depth = float(targets[frame,side]@normal)
                    amount = penetration[frame,side]
                    if s['state'][frame,side] <= 0 and depth < -1e-6:
                        targets[frame,side] *= (depth+amount)/depth
                    else:
                        targets[frame,side] += amount*normal
            baseline = d.copy()
            if bool(p.get('support_image_refined',False)):
                baseline['translation'] = p['translation'].copy()
                baseline['transforms'] = np.array([world_fk(a,b,d) for a,b in zip(p['poses'],p['translation'])])
            manifest = json.loads((folder/'manifest.json').read_text())
            shift,_ = fit_root(baseline['transforms'],targets,np.ones((frame_count,2),bool),baseline,manifest)
            p['translation'] = baseline['translation'].copy()+shift
            for frame in range(frame_count):
                check_cancel()
                for side in range(2):
                    fit_leg(frame,side,targets[frame,side])

    np.savez_compressed(folder/'final_parameters.npz',**p)
    np.savez(output/'geometry.npz',vertices_camera=vertices,joints_camera=joints,source_frames=p['source_frames'])
    np.savez_compressed(output/'transforms.npz',transforms=world)
    s['targets_final'] = targets
    np.savez_compressed(folder/'support.npz',**s)
    report = dict(native_min_sole_height_mm=(heights.min(0)*1000).tolist(),
                  native_max_sole_height_mm=(heights.max(0)*1000).tolist(),
                  correction_passes=len(correction_passes),ground_unchanged=True,
                  correction_max_mm=float(np.max(correction_passes)*1000) if correction_passes else 0,
                  flat_contact_drift_mm=[])
    for side in range(2):
        for lo,hi in runs(s['state'][:,side]==3):
            position = world[lo:hi,:,:,3][:,[70,75][side],:3]
            report['flat_contact_drift_mm'].append(
                dict(side=side,start=int(lo),end=int(hi-1),
                     max_mm=float(np.linalg.norm(position-position[:1],axis=-1).max()*1000)))
    (output/'clearance_report.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-sole-scope',type=Path,
                        help='Limit sole repairs to the explicitly edited side and frames.')
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(package))
    from mha_reference.paths import ENGINE
    sys.path.insert(0,str(ENGINE))
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    root = Path(os.environ['MHA_JOB_DIR'])
    decode_job(root/'demo'/os.environ.get('MHA_REFERENCE_CLIP','run'),
               isolated_scope=args.isolated_sole_scope)
