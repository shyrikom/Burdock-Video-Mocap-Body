"""Recover a visible arm displaced by a torso or root adjustment."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_visible_limb import fit_chain
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.limb_depth import project


def refine(folder, evidence):
    motion = archive(folder/'solved/transforms.npz')
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    frames = params['source_frames']
    camera = folder/'camera_motion_report.json'
    if (len(frames)<7 or not np.array_equal(frames,tracks['source_frames'])
            or not camera.is_file() or read(camera).get('status')!='stationary'):
        return {'applied': []}
    meta = read(folder/'manifest.json')
    center, focal = np.asarray(meta['image_size'])/2, meta['focal_px']
    support = archive(folder/'support.npz')
    rows = read(folder/'observations.json')
    primary = np.asarray([row['xy'] for row in rows])
    scores = np.asarray([row['scores'] for row in rows])
    alternate = tracks['xyc']
    world = motion['transforms']
    native = archive(folder/'native_cache.npz')
    shape = archive(folder/'solved/geometry.npz')
    torso = np.linalg.norm(alternate[:,5:7,:2].mean(1)-alternate[:,9:11,:2].mean(1),axis=1)
    identity = np.broadcast_to(np.eye(3),(len(frames),3,3))
    report, rejected = [], []
    runtime = None
    for side,chain in enumerate(ARM_CHAINS):
        source = alternate[:,[7+side,(62,41)[side]]]
        body = primary[:,[7+side,9+side]]
        consensus = np.linalg.norm(body-source[...,:2],axis=2).max(1)
        stable = (source[...,2].min(1)>.83) & (scores[:,[7+side,9+side]].min(1)>2.5)
        stable &= consensus<np.maximum(4.,.04*torso)
        stable &= (world[:,chain[-1],:3,3]@support['ground_normal']-support['ground_offset'])>.25
        target = .65*source[...,:2]+.35*body
        initial = project(world[...,:3,3][:,chain[1:]],focal,center)
        old_error = np.linalg.norm(initial-target,axis=2)
        wrong = stable & (old_error.mean(1)>np.maximum(3.3,.025*torso))
        if wrong.sum()<max(6,len(frames)//6):
            continue
        score = np.where(wrong,1.8,np.where(stable,.55,9.))
        aim = np.where(stable[:,None,None],target,initial)
        weight = np.broadcast_to(score[:,None],aim.shape[:2]).copy()
        scratch = dict(params,poses=params['poses'].copy())
        ids = np.arange(len(frames))
        fit_chain(scratch,native,world,chain,ids,identity,focal,center,aim,weight,slice(0,len(ids)))
        if runtime is None:
            sys.path.insert(0, str(ENGINE))
            from reference_pose.native_surface import decoder, save_result, surface
            runtime = decoder(ENGINE,params,native)
            faces = torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],
                                read(folder/'skin_joint_names.json'))
        v,j,w = surface(runtime,scratch['poses'],params['translation'])
        before = forearm_inside_torso(world,shape['vertices_camera'],faces,focal)
        after = forearm_inside_torso(w,v,faces,focal)
        blocked = np.flatnonzero((after & ~before).reshape(len(frames),-1).any(1))
        if len(blocked):
            base = params['poses']
            delta = scratch['poses'] @ base.transpose(0,1,3,2)
            delta = Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(*base.shape[:2],3)
            for strength in (1., .72, .50):
                if len(blocked)>max(3,len(frames)//5):
                    break
                distance = np.min(np.abs(ids[:,None]-blocked),axis=1)
                gain = strength*np.clip((distance-1.)/3.,0.,1.)
                turn = Rotation.from_rotvec((delta*gain[:,None,None]).reshape(-1,3)).as_matrix()
                scratch['poses'] = turn.reshape(base.shape).astype(base.dtype) @ base
                v,j,w = surface(runtime,scratch['poses'],params['translation'])
                after = forearm_inside_torso(w,v,faces,focal)
                current = np.flatnonzero((after & ~before).reshape(len(frames),-1).any(1))
                if not len(current):
                    break
                blocked = np.union1d(blocked,current)
        corrected = project(w[...,:3,3][:,chain[1:]],focal,center)
        error = np.linalg.norm(corrected-target,axis=2)
        wrist_accel = [np.linalg.norm(np.diff(x[:,1],n=2,axis=0),axis=1) for x in (initial, corrected)]
        if (error[wrong].mean()>.8*old_error[wrong].mean() or np.any(after & ~before)
                or np.quantile(wrist_accel[1],.9)>1.25*np.quantile(wrist_accel[0],.9)):
            rejected.append(dict(side=('left','right')[side], error_px=[float(a[wrong].mean())
                                 for a in (old_error,error)], new_overlap_frames=int((after & ~before).sum()),
                                 acceleration_p90_px=[float(np.quantile(x,.9)) for x in wrist_accel]))
            continue
        params['poses'] = scratch['poses']
        shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = v,j,w
        world = w
        report.append(dict(side=('left','right')[side],frames=frames[wrong].tolist(),
                           error_px=[float(a[wrong].mean()) for a in (old_error,error)],
                           guarded_frames=frames[blocked].tolist()))
    if report:
        save_result(folder,params,shape,motion)
    return {'applied': report, 'rejected': rejected}


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'visible_arm_alignment_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
