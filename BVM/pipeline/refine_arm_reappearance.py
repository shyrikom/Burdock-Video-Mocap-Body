"""Check a hidden-hand reconstruction against the decoded native surface."""

import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mha_reference.paths import ENGINE
from reference_pose.arm_reappearance import propose
from reference_pose.arm_visibility import forearm_inside_torso,torso_faces


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def refine(folder):
    geometry=archive(folder/'solved/geometry.npz')
    transforms=archive(folder/'solved/transforms.npz')
    params=archive(folder/'final_parameters.npz')
    native=archive(folder/'native_cache.npz')
    manifest=read(folder/'manifest.json')
    observations=read(folder/'observations.json')
    mesh=geometry['vertices_camera']
    world=transforms['transforms']
    if not np.array_equal(params['source_frames'],[row['frame'] for row in observations]):
        raise ValueError('The arm observations do not match the decoded pose frames.')
    faces=torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],
                      read(folder/'skin_joint_names.json'))
    focal,fps=manifest['focal_px'],manifest['fps']
    xy=np.array([r['xy'] for r in observations])
    scores=np.array([r['scores'] for r in observations])
    poses,changed,events=propose(params,native,world,mesh,faces,xy,scores,focal,fps)
    if not events:
        return dict(applied=[])

    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    runtime=decoder(ENGINE,params,native)
    vertices,joints,fitted=surface(runtime,poses[changed],params['translation'][changed])
    before=forearm_inside_torso(world[changed],mesh[changed],faces,focal)
    after=forearm_inside_torso(fitted,vertices,faces,focal)
    support=archive(folder/'support.npz')
    soles=np.union1d(support['sole_left'],support['sole_right'])
    maximum_sole=float(np.linalg.norm(vertices[:,soles]-mesh[changed][:,soles],axis=-1).max()*1000)
    if np.any(after & ~before) or maximum_sole>.1:
        return dict(applied=[],rejected=events,max_sole_vertex_shift_mm=maximum_sole)

    params['poses']=poses
    transforms['transforms'][changed]=fitted
    geometry['vertices_camera'][changed]=vertices
    geometry['joints_camera'][changed]=joints
    save_result(folder,params,geometry,transforms)
    return dict(applied=events,max_sole_vertex_shift_mm=maximum_sole)


if __name__=='__main__':
    path=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report=refine(path)
    (path/'arm_reappearance_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
