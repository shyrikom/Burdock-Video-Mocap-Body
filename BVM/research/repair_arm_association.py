"""Recover a far arm when one detector jumps to a different image feature."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.hidden_arm import runs
from research.evaluate_occluded_arms import source_body


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def length(array):
    return np.linalg.norm(array,axis=-1)


def project(points,focal,center):
    return points[..., :2]*focal/points[..., 2:]+center


def fit_chain(chain, observations, focal, center, preserve_depth=False):
    """Fit an interval between stable poses with fixed bone lengths."""
    links = np.diff(chain,axis=1)
    lengths = length(links)
    count = len(chain)
    anchors = np.linspace(0.,1.,count)[:,None]
    depth = links[...,2] if preserve_depth else (1-anchors)*links[0,:,2]+anchors*links[-1,:,2]
    directions = np.empty_like(links)
    proximal = chain[:,0].copy()
    for bone in range(2):
        z = proximal[:,2]+depth[:,bone]
        endpoint = np.column_stack(((observations[:,bone]-center)*z[:,None]/focal,z))
        offset = endpoint-proximal
        directions[:,bone] = offset/length(offset)[:,None]
        proximal += directions[:,bone]*lengths[:,bone,None]
    directions[[0,-1]]=links[[0,-1]]/lengths[[0,-1],:,None]
    def rebuild(x):
        directions[1:-1] = x.reshape(count-2,2,3)
        link = directions*lengths[...,None]/np.maximum(length(directions)[...,None],1.e-9)
        return chain[:,:1]+np.cumsum(link,axis=1),link
    def residual(x):
        joints,link = rebuild(x)
        error = project(joints,focal,center)-observations
        result = [error[1:-1].ravel()/3.,np.diff(error,axis=0).ravel()/4.,
                  (link[1:-1,:,2]-depth[1:-1]).ravel()/.13,
                  np.diff(link,n=2,axis=0).ravel()/.045]
        return np.concatenate(result)
    x0 = directions[1:-1].ravel().copy()
    solved = least_squares(residual,x0,loss='soft_l1',max_nfev=65)
    if not np.isfinite(solved.x).all():
        raise ValueError('Invalid limb fit')
    return np.concatenate([chain[:,:1],rebuild(solved.x)[0]],axis=1)


def place_chain(params, seed, world, joints, frames, before_chain, after_chain):
    candidate, evaluated = [], []
    for i,before,after in zip(frames,before_chain,after_chain):
        pose=params['poses'][i].copy()
        t=params['translation'][i]
        orientations=world[i,list(joints),:3,:3].copy()
        for link,(old_link,new_link) in enumerate(zip(np.diff(before,axis=0),np.diff(after,axis=0))):
            orientations[link]=between(old_link,new_link)@orientations[link]
        for joint,rotation in zip(joints,orientations):
            set_world(pose,world_fk(pose,t,seed),joint,rotation,seed)
        candidate.append(pose)
        evaluated.append(world_fk(pose,t,seed))
    return np.stack(candidate),np.stack(evaluated)


def write(previous, output, params, target, source, report, name):
    dest=output/'demo/body'
    dest.mkdir(parents=True,exist_ok=True)
    for file in ('manifest.json','support.npz','native_cache.npz','observations.json','topology.json'):
        shutil.copy2(previous/'demo/body'/file,dest/file)
    shutil.copy2(previous/'config.json',output/'config.json')
    np.savez_compressed(dest/'support_parameters.npz',**params)
    np.savez_compressed(output/(name+'.npz'),source_frames=source,delta=target)
    (output/(name+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')


def fit_association(body, alternate, skin):
    m=read(body/'manifest.json')
    focal,center=m['focal_px'],np.array(m['image_size'])/2
    params,seed,world=source_body(body)
    frames=params['source_frames']
    with np.load(alternate) as data:
        if not np.array_equal(data['source_frames'],frames):
            raise ValueError('Alternate observations have a different frame grid')
        track=data['xyc'][:,[[7,62],[8,41]]]
    with np.load(body/'solved/geometry.npz') as data:
        mesh=data['vertices_camera']
    with np.load(skin/'skinning.npz') as data:
        torso=torso_faces(np.array(read(body/'topology.json')),data['weights'],read(skin/'skin_joint_names.json'))
    rtmw=np.asarray([row['xy'] for row in read(body/'observations.json')])[:,[[7,9],[8,10]]]
    pts=world[..., :3,3][:,ARM_CHAINS]
    pixels=project(pts,focal,center)
    observed=track[...,:2]
    scale=length(np.diff(pts,axis=2)).sum(2)*focal/pts[:,:,0,2]
    pair=length(observed[:,0]-observed[:,1])
    overlap=(pair[:,0]<.32*scale.mean(1)) & (pair[:,1]<.20*scale.mean(1))
    detector_gap=length(observed-rtmw)
    fit_gap=length(observed-pixels[:,:,1:])
    target=np.tile(np.eye(3),(len(world),2,2,1,1))
    report=[]
    for side,joints in enumerate(ARM_CHAINS):
        near=1-side
        farther=pts[:,side,0,2]>pts[:,near,0,2]+.075
        near_confirmed=(detector_gap[:,near]<scale[:,near,None]*.20).all(1)
        plausible=overlap&farther&near_confirmed&(track[...,2].min((1,2))>.65)
        outlier=(detector_gap[:,side,1]>.44*scale[:,side])&(fit_gap[:,side,1]>.28*scale[:,side])
        errors=plausible & outlier
        for first,last in runs(errors):
            if not 2<=last-first<=max(3,round(.45*m['fps'])) or first<2 or last+1>=len(world):
                continue
            # Allow a neighbouring frame to join the fit if the same overlap
            # persists and the previously fitted arm is still misplaced.
            begin=first-1 if plausible[first-1] and fit_gap[first-1,side,1]>.10*scale[first-1,side] else first
            end=last+1 if plausible[last] and fit_gap[last,side,1]>.10*scale[last,side] else last
            idx=np.arange(begin-1,end+1)
            anchors=observed[idx,side].copy()
            anchors[[0,-1]]=pixels[idx[[0,-1]],side,1:]
            old=pts[idx,side]
            new=fit_chain(old,anchors,focal,center)
            changed=idx[1:-1]
            candidate,evaluated=place_chain(params,seed,world,joints,changed,old[1:-1],new[1:-1])
            before=forearm_inside_torso(world[changed],mesh[changed],torso,focal)
            after=forearm_inside_torso(evaluated,mesh[changed],torso,focal)
            before_error=fit_gap[changed,side,1]
            after_error=length(project(evaluated[:,joints[-1],:3,3],focal,center)-observed[changed,side,1])
            accepted=not (after&~before).any() and np.median(after_error)<.60*np.median(before_error)
            report.append(dict(side=('left','right')[side],frames=frames[changed].tolist(),accepted=bool(accepted),
                               wrist_error_before_px=before_error.tolist(),wrist_error_after_px=after_error.tolist()))
            if accepted:
                params['poses'][changed]=candidate
                target[changed,side]=evaluated[:,joints[:2],:3,:3]@world[changed][:,joints[:2],:3,:3].swapaxes(-1,-2)
    return params,target,frames,report


def repair(previous, alternate, skin, output):
    if previous.resolve()==output.resolve():
        raise ValueError('Use a separate job')
    params,target,frames,report=fit_association(previous/'demo/body',alternate,skin)
    write(previous,output,params,target,frames,report,'arm_association')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous','alternate','skin','output'):
        p.add_argument(name,type=Path)
    repair(**vars(p.parse_args()))
