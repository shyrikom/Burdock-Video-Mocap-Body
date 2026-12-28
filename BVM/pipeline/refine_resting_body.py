"""Refine the mesh and the editable skeleton on a corroborated resting pose."""

import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference_pose.resting_body import resting_body_evidence
from reference_pose.resting_knee import repair as repair_resting_knee


def run(folder):
    with (folder/'manifest.json').open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    with (folder/'observations.json').open(encoding='utf-8') as stream:
        observations = json.load(stream)
    with np.load(folder/'solved/transforms.npz', allow_pickle=False) as data:
        positions = data['transforms'][..., :3, 3]
    with np.load(folder/'final_parameters.npz', allow_pickle=False) as data:
        frames = data['source_frames']
    with np.load(folder/'support.npz', allow_pickle=False) as data:
        normal, floor = data['ground_normal'], float(data['ground_offset'])

    if len(positions) != len(frames) or frames.tolist() != [row['frame'] for row in observations]:
        raise ValueError('Resting body needs observations on the current source frame grid.')
    evidence = resting_body_evidence(positions, np.asarray([row['xy'] for row in observations]),
                                      np.asarray([row['scores'] for row in observations]), frames,
                                      manifest['fps'], normal, floor, manifest['focal_px'],
                                      np.asarray(manifest['image_size']) / 2)
    if evidence is None:
        return {'status': 'no_sustained_rest'}

    from mha_reference.paths import ENGINE
    from reference_pose.resting_body_fit import RejectedRestingPose, archive, settle
    try:
        params, mesh, skeleton, support, report = settle(folder, {}, None, evidence)
    except RejectedRestingPose as error:
        return {'status': 'rejected', 'reason': str(error)}

    native = archive(folder/'native_cache.npz')
    report['resting_knee'] = repair_resting_knee(manifest, observations, evidence, params, mesh,
                                                skeleton, support, native, ENGINE)
    from reference_pose.native_surface import save_result
    # Prepare the new contact classification before publishing the mesh and skeleton.
    # This job directory only becomes visible to Maya after its worker succeeds.
    support_path = folder/'support.resting.npz'
    np.savez_compressed(support_path, **support)
    save_result(folder, params, mesh, skeleton)
    os.replace(support_path, folder/'support.npz')
    return {'status': 'applied', 'near_hand': evidence['near_hand'], **report}


if __name__ == '__main__':
    job = Path(os.environ['MHA_JOB_DIR'])
    folder = job/'demo'/os.environ.get('MHA_REFERENCE_CLIP', 'body')
    report = run(folder)
    (folder/'resting_body_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
