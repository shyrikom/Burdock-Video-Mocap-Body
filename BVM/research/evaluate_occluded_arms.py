"""Compare two local motion priors on truly blocked arm rays and held-out visible poses."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_occlusion,torso_faces
from reference_pose.grip import world_fk
from reference_pose.hidden_arm import agreed_occlusion,reconstruct


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def source_body(body):
    with np.load(body/'final_parameters.npz') as f:params=dict(f)
    with np.load(body/'native_cache.npz') as f:seed=dict(f)
    world=np.load(body/'solved/transforms.npz')['transforms'].astype(float)
    if len(world)!=len(params['source_frames']):
        raise ValueError('Pose frames and decoded transform frames differ')
    return params,seed,world


def on_grid(values,src,frames):
    if len(values)!=len(src) or len(src)<2 or np.any(np.diff(src)<=0):
        raise ValueError('The motion prior needs increasing source-frame numbers')
    if np.array_equal(src,frames):return values
    times=np.clip(frames,src[0],src[-1])
    if values.ndim==4 and values.shape[-2:]==(4,4):
        out=np.tile(np.eye(4),(len(frames),values.shape[1],1,1))
        out[...,:3,3]=on_grid(values[...,:3,3],src,frames)
        for j in range(1,values.shape[1]):
            out[:,j,:3,:3]=Slerp(src,Rotation.from_matrix(values[:,j,:3,:3]))(times).as_matrix()
        return out
    return np.stack([np.interp(times,src,col) for col in values.reshape(len(src),-1).T],axis=1).reshape(len(times),*values.shape[1:])


def detect(body, skin, motion, output, focal):
    params,_,world=source_body(body)
    meta=read(body/'manifest.json')
    vertices=np.load(body/'solved/geometry.npz')['vertices_camera']
    faces=np.asarray(read(body/'topology.json'))
    names=read(skin/'skin_joint_names.json')
    with np.load(skin/'skinning.npz') as f:tri=torso_faces(faces,f['weights'],names)
    points=np.array(ARM_CHAINS)[:,1:]
    points=np.column_stack([points,[26,54]])
    state,depth=torso_occlusion(world[...,:3,3][:,points],vertices,tri,meta['focal_px'])
    with np.load(motion) as m:
        src=m['source_frames']
        motion_world=m['transforms']
        motion_mesh=m['vertices']
    source=params['source_frames']
    tail=max(1,int(np.ceil(meta['fps']/30.)))
    if (len(src)!=len(motion_world) or src[0]!=source[0]
            or not source[-1]-tail<=src[-1]<=source[-1] or np.any(np.diff(src)<=0)):
        raise ValueError('Motion prior does not cover the selected video range')
    alternate,dep2=torso_occlusion(motion_world[...,:3,3][:,points],motion_mesh,tri,focal)
    indices=np.array([np.argmin(abs(src-i)) for i in params['source_frames']])
    rows=read(body/'observations.json')
    scores=np.array([r['scores'] for r in rows])[:,[9,10]]
    output.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output,state=state,depth=depth,motion=alternate[indices],torso=tri,
                        motion_depth=dep2[indices],scores=scores,source_frames=params['source_frames'])


def assess(body, visibility, prior, masked, reference, output):
    params,seed,world=source_body(body)
    meta=read(body/'manifest.json')
    fps=meta['fps']
    frames=params['source_frames']
    with np.load(visibility) as f:
        elbow,wrist=agreed_occlusion(f['state'],f['motion'],f['scores'])
        torso=f['torso']
        if not np.array_equal(frames,f['source_frames']):raise ValueError('Different source frames')
    mesh=np.load(body/'solved/geometry.npz')['vertices_camera']
    original_inside=forearm_inside_torso(world,mesh,torso,meta['focal_px'])
    def guard(poses,evaluated):
        weights=np.ones((len(world),2))
        initial=poses.copy()
        for _ in range(4):
            inside=forearm_inside_torso(evaluated,mesh,torso,meta['focal_px'])
            bad=(inside.sum(-1)>original_inside.sum(-1))
            if not bad.any():return poses,evaluated,inside
            for s,chain in enumerate(ARM_CHAINS):
                impact=np.flatnonzero(bad[:,s])
                if not len(impact):continue
                distance=np.min(abs(np.arange(len(world))[:,None]-impact),axis=1)
                weights[:,s]=np.minimum(weights[:,s],distance.clip(0,.15*fps)/(.15*fps))
                joints=np.asarray(chain)-1
                delta=initial[:,joints]@params['poses'][:,joints].swapaxes(-1,-2)
                vectors=Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(-1,3,3)
                delta=Rotation.from_rotvec((weights[:,s,None,None]*vectors).reshape(-1,3)).as_matrix()
                poses[:,joints]=delta.reshape(-1,3,3,3)@params['poses'][:,joints]
            evaluated=np.stack([world_fk(q,t,seed) for q,t in zip(poses,params['translation'])])
        raise ValueError('Поверхность корпуса пересекается с восстановленной рукой')
    ref=np.load(reference)['landmarks'][:,[[11,13,15],[12,14,16]]]
    ids=np.array(ARM_CHAINS)
    report={}
    for name,path in [('original',None),('temporal_anchored',prior),('masked_anchored',masked)]:
        if path is None:
            poses=params['poses']
            evaluated=world
            inside=original_inside
        elif path.is_file():
            with np.load(path) as f:motion=on_grid(f['transforms'],f['source_frames'],frames)
            poses=reconstruct(world,params,seed,motion,elbow,wrist,fps)
            evaluated=np.stack([world_fk(q,t,seed) for q,t in zip(poses,params['translation'])])
            poses,evaluated,inside=guard(poses,evaluated)
            np.savez_compressed(output/(name+'_parameters.npz'),**dict(params,poses=poses))
            np.savez_compressed(output/(name+'_transforms.npz'),transforms=evaluated)
        else:
            continue
        p=evaluated[..., :3,3][:,ids]
        uv=p[..., :2]/p[...,2:]*meta['focal_px']+np.array(meta['image_size'])/2
        err=np.linalg.norm(uv-ref[...,:2],axis=-1)
        shift=np.linalg.norm(evaluated[..., :3,3]-world[..., :3,3],axis=-1)
        rotation=evaluated[:,ids[:,1:],:3,:3]
        moved=rotation[1:]@rotation[:-1].swapaxes(-1,-2)
        steps=np.rad2deg(Rotation.from_matrix(moved.reshape(-1,3,3)).magnitude()).reshape(moved.shape[:3])
        jerk=np.linalg.norm(np.diff(p-p[:,:,:1],n=3,axis=0),axis=-1)*100
        near=wrist[1:-2]|wrist[2:-1]|wrist[:-3]|wrist[3:]
        right_jerk=jerk[:,1,2][near[:,1]]
        visible=(ref[...,2]>.8)&np.isfinite(err)
        result=dict(wrist_hidden=wrist.sum(0).tolist(),elbow_hidden=elbow.sum(0).tolist(),
                    forearm_inside_samples=inside.sum((0,2)).tolist(),
                    hidden_wrist_jerk_p95_cm=float(np.percentile(right_jerk,95)) if len(right_jerk) else None,
                    visible_wrist_p95_px=float(np.percentile(err[:,:,2][visible[:,:,2]],95)) if visible[:,:,2].any() else None,
                    visible_elbow_p95_px=float(np.percentile(err[:,:,1][visible[:,:,1]],95)) if visible[:,:,1].any() else None,
                    max_foot_change_mm=float(shift[:,[70,71,75,76]].max()*1000))
        if len(p)>254:
            focus=slice(232,254)
            result['turn_max_steps_deg']=steps[focus,1].max(0).tolist()
            result['turn_wrist_jerk_peak_cm']=float(jerk[focus,1,2].max())
        report[name]=result
    (output/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    check=sub.add_parser('detect')
    for n in ('body','skin','motion','output'):check.add_argument(n,type=Path)
    check.add_argument('--focal',type=float,required=True)
    cmp=sub.add_parser('compare')
    for n in ('body','visibility','prior','masked','reference','output'):cmp.add_argument(n,type=Path)
    args=vars(p.parse_args())
    mode=args.pop('mode')
    (detect if mode=='detect' else assess)(**args)
