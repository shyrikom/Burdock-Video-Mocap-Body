"""Accept a thigh-twist correction only after checking the actual skinned soles."""

import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mha_reference.paths import ENGINE
from reference_pose.contact_twist import CHAINS, propose, twist_profile


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def refine(folder):
    params=load(folder/'final_parameters.npz')
    native=load(folder/'native_cache.npz')
    support=load(folder/'support.npz')
    transforms=load(folder/'solved/transforms.npz')
    before=transforms['transforms']
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    poses,changed,events=propose(params,native,before,support['state'],manifest['fps'])
    if not events:
        return dict(applied=[],considered=0)

    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface

    geometry=load(folder/'solved/geometry.npz')
    runtime=decoder(ENGINE,params,native)
    vertices,joints,world=surface(runtime,poses[changed],params['translation'][changed])
    after=before.copy()
    after[changed]=world
    original_surface=geometry['vertices_camera'][changed]
    sides=(support['sole_left'],support['sole_right'])
    soles=np.union1d(*sides)
    center=float(np.linalg.norm(after[..., :3,3]-before[..., :3,3],axis=-1).max())
    sole=float(np.linalg.norm(vertices[:,soles]-original_surface[:,soles],axis=-1).max())
    held=0.
    for side,ids in enumerate(sides):
        mask=support['state'][changed,side]>0
        if mask.any():
            held=max(held,float(np.linalg.norm(vertices[mask][:,ids]-original_surface[mask][:,ids],axis=-1).max()))
    sole_min=float(np.min(vertices[:,soles]@support['ground_normal']-support['ground_offset']))
    report=dict(applied=[],considered=len(events),max_joint_center_shift_mm=center*1000,
                max_sole_vertex_shift_mm=sole*1000,max_supported_sole_vertex_shift_mm=held*1000,
                new_minimum_sole_mm=sole_min*1000)
    if center>.0001 or held>.00015 or sole_min<.0013:
        return dict(report,rejected='position or native sole changed')
    for event in events:
        hip,knee=CHAINS[event['side']]
        _,_,twist=twist_profile(after,hip,knee)
        event['twist_after_deg']=float(abs(np.degrees(twist[event['index']-1])))
        if event['twist_after_deg']>=.65*event['twist_before_deg']:
            return dict(report,rejected='twist peak not reduced')

    params['poses']=poses
    transforms['transforms']=after
    geometry['vertices_camera'][changed]=vertices
    geometry['joints_camera'][changed]=joints
    save_result(folder,params,geometry,transforms)
    return dict(report,applied=events)


if __name__=='__main__':
    folder=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report=refine(folder)
    (folder/'contact_twist_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
