"""Retain floor contacts while recovering a measured knee on its feasible arc."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pose.apply_reach import apply_reach
from reference_pose.supported_knee import fit


def resolve(body):
    manifest = json.loads((body/'manifest.json').read_text(encoding='utf8'))
    rows = json.loads((body/'observations.json').read_text(encoding='utf8'))
    xy = np.array([row['xy'] for row in rows])
    confidence = np.array([row['scores'] for row in rows])
    with np.load(body/'solved/transforms.npz') as data:
        world = data['transforms'].astype(float)
    with np.load(body/'native_cache.npz') as data:
        seed = dict(data)
    center = np.array(manifest['image_size'])/2
    points = world[..., :3, 3]
    desired = points[:, [69,74]].copy()
    for side, (ids, tracks) in enumerate((([68,69,70],[11,13,15]), ([73,74,75],[12,14,16]))):
        desired[:, side] = fit(points[:, ids], seed['transforms'][..., :3, 3][:, ids],
                               xy[:, tracks], confidence[:, tracks], manifest['focal_px'],
                               center, manifest['fps'])
    moved = np.linalg.norm(desired-points[:, [69,74]], axis=2) > 1e-6
    if moved.any():
        with np.load(body/'final_parameters.npz') as data:
            params = dict(data)
        targets = dict(shift=np.zeros((len(world),3)), ankle=points[:, [70,75]], knee=desired)
        poses, translation = apply_reach(params, seed, world, targets)
        params.update(poses=poses, translation=translation)
        np.savez_compressed(body/'support_parameters.npz', **params)
    report = dict(applied=bool(moved.any()), changed_samples=moved.sum(axis=0).tolist())
    (body/'supported_knee_report.json').write_text(json.dumps(report), encoding='utf8')
    print(report, flush=True)


if __name__ == '__main__':
    resolve(Path(os.environ['MHA_JOB_DIR'])/'demo/body')
