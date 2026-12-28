"""Validate the exact surface before publishing a pan-compensated result."""

import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.trial_pan_palm_support import archive, read, refine


def run(body):
    fitted = refine(body)
    applied = []
    if fitted is not None:
        params, geometry, transforms, report = fitted
        frames = params['source_frames']
        for hold in report['observed_wrist_intervals']:
            start, end = np.searchsorted(frames, [hold['frames'][0], hold['frames'][-1]])
            record = dict(side=hold['side'], start=int(start), end=int(end))
            if hold.get('evidence') == 'visible_fingertips_with_companion_support':
                record['keep_wrist_orientation'] = True
            applied.append(record)
    else:
        geometry = archive(body/'solved/geometry.npz')
        report = {}

    support = archive(body/'support.npz')
    heights = geometry['vertices_camera'] @ support['ground_normal'] - float(support['ground_offset'])
    feet = np.stack([heights[:, support['sole_'+side]].min(1) for side in ('left', 'right')], axis=1)
    flat = support['state'] == 3
    if heights.min() < -.002 or (flat.any() and feet[flat].max() > .018):
        raise ValueError('The compensated surface or planted feet do not match the estimated floor.')
    floor = archive(body/'automatic_support.npz')
    shift = read(body/'support_report.json')['root_fit']['max_torso_projection_change_px']
    if shift > .18 * float(floor['body_height_px']):
        raise ValueError('Grounding moves the visible torso too far from the original capture.')

    if fitted is not None:
        from reference_pose.native_surface import save_result
        save_result(body, params, geometry, transforms)
    (body/'palm_support_report.json').write_text(json.dumps(dict(applied=applied, **report), indent=2), encoding='utf-8')


if __name__ == '__main__':
    run(Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ['MHA_REFERENCE_CLIP'])
