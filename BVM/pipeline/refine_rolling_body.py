"""Fit the observed first supports and head motion of a body roll."""

import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mha_reference.paths import ENGINE
from reference_pose.automatic_support import runs
from reference_pose.body_support import read


def run(folder):
    evidence = read(folder/'rolling_evidence.json')
    if evidence['status'] != 'observed':
        return {'status': evidence['status']}

    sys.path.insert(0, str(ENGINE))
    from reference_pose.body_support_fit import NoSupportedRoll, solve
    from reference_pose.native_surface import decoder, save_result, surface
    from reference_pose.resting_body_fit import archive

    dense = folder/'rolling_face/observations.json' if evidence['dense_face'] else None
    try:
        params, torso, report = solve(folder, dense, evidence['contacts'], evidence['pose'])
    except NoSupportedRoll as error:
        return {'status': 'rejected', 'reason': str(error)}
    original = archive(folder/'final_parameters.npz')
    mesh = archive(folder/'solved/geometry.npz')
    transforms = archive(folder/'solved/transforms.npz')
    support = archive(folder/'support.npz')
    native = archive(folder/'native_cache.npz')
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    moved = np.max(abs(params['translation'] - original['translation']), axis=1) > 1.e-7
    turned = np.max(abs(params['poses'] - original['poses']), axis=(1,2,3)) > 1.e-7
    edited = moved | turned
    if not edited.any():
        return {'status': 'unchanged'}

    runtime = decoder(ENGINE, params, native)
    vertices, joints, world = surface(runtime, params['poses'][edited], params['translation'][edited])
    old_height = mesh['vertices_camera'] @ normal - floor
    new_height = vertices @ normal - floor
    minimum = old_height.min(1).copy()
    minimum[edited] = new_height.min(1)
    # Allow millimetre-scale exact skinning clearance around the measured
    # palm and torso contacts. Leave actual standing locks intact.
    protected = (support['state'] != 0).any(1)
    patchable = edited & ~protected & (minimum > -.023)
    correction = np.where(patchable, np.maximum(.0015 - minimum, 0.), 0.)
    for distance in (1, 2):
        influence = (1. - distance/3.)**2
        correction = np.maximum(correction, np.r_[np.zeros(distance), correction[:-distance]]*influence*patchable)
        correction = np.maximum(correction, np.r_[correction[distance:], np.zeros(distance)]*influence*patchable)
    correction = correction[edited]
    params['translation'][edited] += correction[:, None] * normal
    vertices += correction[:, None, None] * normal
    joints += correction[:, None, None] * normal
    world[..., :3, 3] += correction[:, None, None] * normal
    new_height += correction[:, None]
    minimum[edited] = new_height.min(1)
    previous_minimum = old_height.min(1)
    regressed = np.flatnonzero(np.minimum(previous_minimum, 0.) - np.minimum(minimum, 0.) > .006)
    if len(regressed):
        return {'status': 'rejected', 'reason': 'The surface falls farther below the floor.',
                'frames': [{'frame': int(params['source_frames'][i]), 'prior_cm': float(previous_minimum[i]*100),
                            'trial_cm': float(minimum[i]*100)} for i in regressed]}
    roll_frames = np.array(report['estimated_torso_contact_frames'], dtype=int)
    torso_before = old_height[roll_frames][:,torso].min(1)
    combined_torso = old_height[:,torso].min(1)
    combined_torso[edited] = new_height[:,torso].min(1)
    weights = archive(folder/'skinning.npz')['weights']
    names = np.asarray(read(folder/'skin_joint_names.json'))
    palms = []
    for track in evidence['contacts']:
        joint = track['joint']
        if joint not in ('LeftHand', 'RightHand'):
            continue
        patch = weights[:, names == joint].sum(1) > .7
        if not patch.any():
            continue
        palm_height = old_height[:, patch].min(1)
        palm_height[edited] = new_height[:, patch].min(1)
        frames = np.asarray(track['positions'])[:, 0]
        valid = np.isin(params['source_frames'], frames) & (palm_height >= -.002) & (palm_height <= .023)
        for first, end in runs(valid):
            if end - first >= 3:
                palms.append(dict(side=joint[0].lower(), start=int(params['source_frames'][first]),
                                  end=int(params['source_frames'][end-1]), keep_wrist_orientation=True,
                                  keep_root_height=True))
    report.update(status='applied', edited_source_frames=params['source_frames'][edited].tolist(),
                  palm_contacts=palms,
                  torso_gap_median_before_cm=float(np.median(torso_before)*100),
                  torso_gap_median_after_cm=float(np.median(combined_torso[roll_frames])*100),
                  minimum_floor_before_cm=float(previous_minimum[roll_frames].min()*100),
                  minimum_floor_after_cm=float(minimum[roll_frames].min()*100))
    mesh['vertices_camera'][edited], mesh['joints_camera'][edited] = vertices, joints
    transforms['transforms'][edited] = world
    save_result(folder, params, mesh, transforms)
    return report


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP', 'body')
    report = run(folder)
    (folder/'rolling_body_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
