"""Reject short unsupported wrist reversals using an independent visibility estimate."""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from refine_arm_reappearance import archive,read
from reference_pose.arm_reappearance import bridge
from reference_pose.native_files import read_gray
from reference_pose.arm_visibility import ARM_CHAINS,forearm_inside_torso,torso_faces
from mha_reference.paths import ENGINE

def candidate_indices(folder):
    rows=read(folder/'observations.json')
    xy=np.asarray([r['xy'] for r in rows])
    scores=np.asarray([r['scores'] for r in rows])
    m=read(folder/'manifest.json')
    w=archive(folder/'solved/transforms.npz')['transforms'][...,:3,3]
    points=w[:,[15,43,4]]
    image=points[...,:2]/points[...,2:]*m['focal_px']
    v=np.diff(image[:,:2]-image[:,2:],axis=0)
    size=np.linalg.norm(xy[:,[5,6]].mean(1)-xy[:,[11,12]].mean(1),axis=1)
    a,b=v[:-1],v[1:]
    la,lb=np.linalg.norm(a,axis=2),np.linalg.norm(b,axis=2)
    peaks=((a*b).sum(2)<-.47*la*lb)&(np.minimum(la,lb)>.065*size[1:-1,None])
    return (np.flatnonzero((peaks&(scores[1:-1,9:11]<3.3)).any(1))+1).tolist()

def refine(folder, masks):
    observations=read(folder/'observations.json')
    m=read(folder/'manifest.json')
    xy=np.asarray([r['xy'] for r in observations])
    scores=np.asarray([r['scores'] for r in observations])
    centers=xy[:,[5,6,11,12]].mean(1)
    scale=np.maximum(1.,np.linalg.norm(xy[:,[5,6]].mean(1)-xy[:,[11,12]].mean(1),axis=1))
    lm=archive(masks/'landmarks.npz')['landmarks']
    if len(lm)!=len(xy):
        raise ValueError('Independent visibility does not match the frame grid')
    tracked=np.linalg.norm(lm[:,[11,12,23,24],:2].mean(1)-centers,axis=1)<.36*scale
    params=archive(folder/'final_parameters.npz')
    if not np.array_equal(params['source_frames'],[r['frame'] for r in observations]):
        raise ValueError('Different observation and animation frame grids')
    native=archive(folder/'native_cache.npz')
    transforms=archive(folder/'solved/transforms.npz')
    geometry=archive(folder/'solved/geometry.npz')
    support=archive(folder/'support.npz')
    world=transforms['transforms']
    mesh=geometry['vertices_camera']
    faces=torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],read(folder/'skin_joint_names.json'))
    def project(points):
        return points[...,:2]/points[...,2:]*m['focal_px']+np.asarray(m['image_size'])/2
    poses=params['poses'].copy()
    changed=np.zeros(len(world),bool)
    events=[]
    for side,chain in enumerate(ARM_CHAINS):
        weak=tracked&(lm[:,15+side,2]<.18)&(scores[:,9+side]<3.3)
        wrist=world[:,chain[-1],:3,3]
        high=wrist@support['ground_normal']-support['ground_offset']>.18
        rel=project(wrist)-project(world[:,4,:3,3])
        vel=np.diff(rel,axis=0)
        for i in range(2,len(world)-2):
            if not weak[i] or not high[i-1:i+2].all():
                continue
            v,u=vel[i-1:i+1]
            lengths=np.linalg.norm([v,u],axis=1)
            if lengths.min()<.065*scale[i] or v@u>-.47*np.prod(lengths):
                continue
            # Keep adjacent exposures intact. A visible elbow remains an anchor.
            elbow=(scores[:,7+side]>3.6)&(lm[:,13+side,2]>.55)
            trial,fitted=bridge(poses,params['translation'],native,world,chain,elbow,i-1,i+1,1.)
            before=forearm_inside_torso(world[i:i+1],mesh[i:i+1],faces,m['focal_px'])
            after=forearm_inside_torso(fitted[1:2],mesh[i:i+1],faces,m['focal_px'])
            if np.any(after & ~before):
                continue
            mask=read_gray(masks/f'{i:04d}.png')
            if mask is None or mask.shape!=tuple(m['image_size'][::-1]):
                continue
            xy_trial=project(fitted[1,chain[-1],:3,3])
            pix=np.rint(xy_trial).astype(int)
            if np.any(pix<0) or np.any(pix>=np.array(mask.shape[::-1])) or not mask[pix[1],pix[0]]:
                continue
            old=np.linalg.norm(v-u)
            new=np.linalg.norm(rel[i-1]+rel[i+1]-2*(xy_trial-project(world[i,4,:3,3])))
            if new>.5*old:
                continue
            poses[i]=trial[0]
            world[i]=fitted[1]
            rel[i]=xy_trial-project(world[i,4,:3,3])
            vel[i-1:i+1]=np.diff(rel[i-1:i+2],axis=0)
            changed[i]=True
            events.append(dict(side=side,frame=int(params['source_frames'][i]),wrist_acceleration_px=[float(old),float(new)]))
    if not events:
        return dict(applied=[])
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,surface,save_result
    vertices,joints,fitted=surface(decoder(ENGINE,params,native),poses[changed],params['translation'][changed])
    soles=np.union1d(support['sole_left'],support['sole_right'])
    drift=float(np.linalg.norm(vertices[:,soles]-mesh[changed][:,soles],axis=-1).max()*1000)
    if drift>.1:
        return dict(applied=[],rejected=events,sole_shift_mm=drift)
    original=archive(folder/'solved/transforms.npz')['transforms'][changed]
    before=forearm_inside_torso(original,mesh[changed],faces,m['focal_px'])
    after=forearm_inside_torso(fitted,vertices,faces,m['focal_px'])
    if np.any(after & ~before):
        return dict(applied=[],rejected=events,reason='new_forearm_intersection')
    params['poses']=poses
    world[changed]=fitted
    geometry['vertices_camera'][changed]=vertices
    geometry['joints_camera'][changed]=joints
    save_result(folder,params,geometry,transforms)
    return dict(applied=events,sole_shift_mm=drift)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--masks',type=Path)
    mode.add_argument('--request',action='store_true')
    args=parser.parse_args()
    folder=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    if args.request:
        (folder/'hidden_wrist_request.json').write_text(json.dumps(candidate_indices(folder)))
        sys.exit()
    report=refine(folder,args.masks)
    (folder/'hidden_wrist_spikes.json').write_text(json.dumps(report,indent=2))
    print(report)
