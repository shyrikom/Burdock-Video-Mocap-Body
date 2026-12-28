"""Reconstruct trunk shape and weight travel on the calibrated supporting legs."""
import json
import os
from pathlib import Path
import sys

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'research')]
from reference_pose.trunk_evidence import fit, apply
from trunk_support_travel import reposition


def solve(body, tracks, frames, output, travel=True):
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    meta=read(body/'manifest.json')
    rows=read(body/'observations.json')
    with np.load(body/'solved/transforms.npz') as f:world=f['transforms'].astype(float)
    with np.load(body/'native_cache.npz') as f:seed=dict(f)
    with np.load(body/'final_parameters.npz') as f:params=dict(f)
    if tracks.shape!=(len(world),77,3) or not np.array_equal(frames,params['source_frames']):
        raise ValueError('Кадры трека позвоночника расходятся с кадрами тела.')
    ids=[11,12,5,6,15,16]
    observations=np.dstack([np.array([r['xy'] for r in rows])[:,ids],
                            np.array([r['scores'] for r in rows])[:,ids]])
    ray,angles=fit(world,observations[:,:4],tracks,meta['focal_px'],meta['fps'])
    poses=apply(world,params,seed,ray,angles)
    translation=params['translation']
    if travel:
        with np.load(body/'support.npz') as f:state=f['state']
        translation=reposition(world,seed,params,poses,observations,tracks[:,[67,72,12,40,69,74]],state,meta)
    temp=output.with_suffix('.pending.npz')
    np.savez_compressed(temp,**dict(params,poses=poses,translation=translation))
    os.replace(temp,output)
    return world,poses,translation,angles,seed


if __name__=='__main__':
    body=Path(os.environ['MHA_JOB_DIR'])/'demo/body'
    with np.load(body/'native77.npz') as data:
        solve(body,data['xyc'],data['source_frames'],body/'support_parameters.npz')
