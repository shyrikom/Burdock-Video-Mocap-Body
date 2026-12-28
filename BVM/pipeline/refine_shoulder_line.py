"""Apply image-space shoulder elevation before decoding the final native skin."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_pose.shoulder_line import solve


def refine(folder):
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    cache=folder/'support_parameters.npz'
    with np.load(cache) as archive:params=dict(archive)
    if params.get('shoulder_line_refined',False):
        return
    with np.load(folder/'native_cache.npz') as archive:skeleton=dict(archive)
    manifest=read(folder/'manifest.json')
    poses,angles=solve(params['poses'],params['translation'],skeleton,read(folder/'observations.json'),
                       manifest['focal_px'],manifest['fps'])
    params.update(poses=poses,shoulder_line_refined=True)
    temp=cache.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**params)
    os.replace(temp,cache)
    print('Shoulder line fit',len(angles),'frames. Maximum clavicle correction',
          round(np.rad2deg(np.max(abs(angles))),2),'degrees',flush=True)


if __name__=='__main__':
    refine(Path(os.environ['MHA_JOB_DIR'])/'demo/body')
