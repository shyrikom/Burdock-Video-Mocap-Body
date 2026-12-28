"""Correct depth discontinuities and reject changes that create new forearm intersections."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pose.arm_visibility import ARM_CHAINS, torso_faces, torso_ray_depths
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import SurfaceConstraint, depth_acceleration, fit, project


CHAINS = {'arms': ((ARM_CHAINS[0], (7,9)), (ARM_CHAINS[1], (8,10))),
          'legs': (((68,69,70),(13,15)), ((73,74,75),(14,16)))}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def capture(folder):
    native = archive(folder/'native_cache.npz')
    supported = (folder/'final_parameters.npz').is_file() and (folder/'solved/geometry.npz').is_file()
    geometry = archive(folder/('solved/geometry.npz' if supported else 'refined_geometry.npz'))
    params = archive(folder/'final_parameters.npz') if supported else native
    world = archive(folder/'solved/transforms.npz')['transforms'] if supported else native['transforms']
    return native, supported, geometry, params, world


def torso(folder, geometry):
    faces = torso_faces(np.asarray(read(folder/'topology.json')), archive(folder/'skinning.npz')['weights'],
                        read(folder/'skin_joint_names.json'))
    return geometry['vertices_camera'], faces


FRACTIONS = np.linspace(0., 1., 5)[None, :]


def sample_intersection(limb, shell, focal):
    samples = limb[:, 1:2] * (1.-FRACTIONS[..., None]) + limb[:, 2:] * FRACTIONS[..., None]
    near, far = torso_ray_depths(samples, *shell, focal)
    z = samples[..., 2, None]
    penetration = (z > near+.030) & (z < far-.030)
    return penetration.sum(-1)>=3, near, far, z, penetration


def clearance_constraint(limb, shell, focal):
    inside, near, far, z, hit = sample_intersection(limb, shell, focal)
    if not inside.any():
        return None
    near_amount = np.zeros(inside.shape)
    far_amount = near_amount.copy()
    near_amount[inside] = np.where(hit, z-near, 0.).sum(-1)[inside] / hit.sum(-1)[inside]
    far_amount[inside] = np.where(hit, far-z, 0.).sum(-1)[inside] / hit.sum(-1)[inside]
    # Pick the nearer skin surface for a whole contiguous set of intersecting
    # frames so clearances cannot alternate from front to back every frame.
    frames = inside.any(-1)
    endpoints = np.flatnonzero(np.diff(np.r_[False,frames,False]))
    sign = np.zeros_like(near_amount)
    boundary = np.zeros_like(near_amount)
    for lo,hi in zip(endpoints[::2],endpoints[1::2]):
        event = np.zeros_like(inside)
        event[lo:hi] = inside[lo:hi]
        toward_camera = near_amount[event].sum() <= far_amount[event].sum()
        sign[event] = -1. if toward_camera else 1.
        boundary[event] = (z[..., 0]-near_amount-.015 if toward_camera else z[..., 0]+far_amount+.015)[event]
    return SurfaceConstraint(FRACTIONS, sign, boundary)


def world_rotations(q, t, native, world, joints, desired, fix_endpoint):
    result = q.copy()
    for i in range(len(q)):
        old = world[i, joints][:,:3,3]
        for j, joint in enumerate(joints[:2]):
            rotation = between(old[j+1]-old[j],desired[i,j+1]-desired[i,j]) @ world[i,joint,:3,:3]
            set_world(result[i],world_fk(result[i],t[i],native),joint,rotation,native)
        if fix_endpoint:
            endpoint = joints[-1]
            # The foot retains its observed roll. A wrist retains its local
            # orientation instead, so its forearm cannot snap underneath it.
            set_world(result[i],world_fk(result[i],t[i],native),endpoint,world[i,endpoint,:3,:3],native)
    return result


def blend_directions(points, fitted, influence):
    original=np.diff(points,axis=1)
    solved=np.diff(fitted,axis=1)
    angles=Rotation.from_matrix(np.array([between(a,b) for a,b in zip(original.reshape(-1,3),solved.reshape(-1,3))]))
    directions=Rotation.from_rotvec(influence*angles.as_rotvec()).apply(original.reshape(-1,3)).reshape(original.shape)
    return np.concatenate((points[:,:1],points[:,:1]+directions.cumsum(axis=1)),axis=1)


def palms_near_floor(folder, geometry):
    support=archive(folder/'support.npz')
    weights=archive(folder/'skinning.npz')['weights']
    names=read(folder/'skin_joint_names.json')
    near=[]
    for palm in ('LeftHand','RightHand'):
        mask=weights[:,[i for i,name in enumerate(names) if name.startswith(palm)]].sum(1)>.75
        clearance=geometry['vertices_camera'][:,mask]@support['ground_normal']-support['ground_offset']
        near.append(bool((clearance.min(1)<.027).any()))
    return near


def step_angles(world):
    matrix = world[..., :3, :3]
    velocity = matrix[1:] @ matrix[:-1].swapaxes(-1,-2)
    return np.rad2deg(Rotation.from_matrix(velocity.reshape(-1,3,3)).magnitude()).reshape(velocity.shape[:2])


def propose(folder, modes, partner=None):
    native,supported,geometry,params,world = capture(folder)
    m = read(folder/'manifest.json')
    obs = read(folder/'observations.json')
    focal, center, fps = m['focal_px'], np.array(m['image_size'])/2, m['fps']
    if params['source_frames'].tolist() != [row['frame'] for row in obs]:
        raise ValueError('The observations do not match the fitted limb frames.')
    p = np.asarray([row['xy'] for row in obs])
    scores = np.asarray([row['scores'] for row in obs])
    q = params['poses'].copy()
    t = params['translation']
    if len(world)<5:
        return params,native,supported,geometry,world,q,[]
    shell = torso(folder,geometry) if 'arms' in modes else None
    shells = [shell] if shell is not None else []
    palm_support=palms_near_floor(folder,geometry) if supported and 'arms' in modes else (False,False)
    if partner is not None:
        other_m = read(partner/'manifest.json')
        _, _, other_geometry, other_params, _ = capture(partner)
        if (other_m['source'] != m['source'] or other_m['focal_px'] != focal
                or not np.array_equal(other_params['source_frames'],params['source_frames'])):
            raise ValueError('Both performers must use the same camera and source frames.')
        shells.append(torso(partner,other_geometry))
    events=[]
    for mode in modes:
        if mode=='legs' and supported:
            continue
        for side,(joints,landmarks) in enumerate(CHAINS[mode]):
            if mode=='arms' and palm_support[side]:
                continue
            points=world[:,joints][..., :3,3].astype(float)
            initial_depth=depth_acceleration(points)
            initial_peak=float(initial_depth.max())
            collision=[sample_intersection(points,item,focal)[0] for item in shells] if mode=='arms' else []
            count=int(sum(x.sum() for x in collision))
            if initial_peak<.080*(30./fps)**2 and count==0:
                continue
            rules=[rule for item in shells if (rule:=clearance_constraint(points,item,focal)) is not None] if mode=='arms' else []
            full=fit(points,p[:,landmarks],scores[:,landmarks],focal,center,fps,rules)
            old_steps=step_angles(world[:,joints])
            for influence in (1.,.7,.45):
                fitted=full if influence==1. else blend_directions(points,full,influence)
                pixel_shift=np.linalg.norm(project(fitted,focal,center)-project(points,focal,center),axis=-1)
                depth=depth_acceleration(fitted)
                new_peak=float(depth.max())
                after=[sample_intersection(fitted,item,focal)[0] for item in shells] if mode=='arms' else []
                after_count=int(sum(x.sum() for x in after))
                clipped_new=any(np.any(a & ~b) for a,b in zip(after,collision))
                same_trajectory=np.percentile(pixel_shift[:,1:],95)<=max(4.,focal*.005)
                new_q=world_rotations(q,t,native,world,joints,fitted,fix_endpoint=mode=='legs')
                new_w=np.array([world_fk(a,b,native) for a,b in zip(new_q,t)])
                new_steps=step_angles(new_w[:,joints])
                accepted=bool(same_trajectory and not clipped_new and new_steps.max()<=old_steps.max()+4.
                              and (new_peak<.83*initial_peak or (after_count<count and new_peak<1.05*initial_peak)))
                if accepted:
                    break
            events.append(dict(mode=mode,side=side,accepted=accepted,influence=influence,
                               peak_depth_change_mm=[1000*initial_peak,1000*new_peak],
                               p95_depth_change_mm=[1000*float(np.percentile(initial_depth,95)),
                                                    1000*float(np.percentile(depth,95))],
                               projection_shift_p95_px=float(np.percentile(pixel_shift[:,1:],95)),
                               angular_step_deg=[float(old_steps.max()),float(new_steps.max())],
                               torso_penetrating_samples=[count,after_count],new_penetration=clipped_new))
            if accepted:
                q=new_q
    return params, native, supported, geometry, world, q, events


def main(folder, modes, partner=None, dry_run=False):
    params,native,supported,geometry,world,poses,events=propose(folder,modes,partner)
    report=dict(events=events,applied=False)
    if not dry_run and any(e['accepted'] for e in events):
        from mha_reference.paths import ENGINE
        sys.path.insert(0,str(ENGINE))
        from reference_pose.native_surface import decoder,save_result,surface
        runtime=decoder(ENGINE,params,native)
        vertices,joints,transforms=surface(runtime,poses,params['translation'])
        if supported:
            support=archive(folder/'support.npz')
            mask=np.union1d(support['sole_left'],support['sole_right'])
            report['max_sole_vertex_shift_mm']=float(np.linalg.norm(vertices[:,mask]-geometry['vertices_camera'][:,mask],axis=-1).max()*1000)
            if report['max_sole_vertex_shift_mm']>.10:
                report['reason']='support_changed'
                return report
        if 'arms' in modes:
            original=torso(folder,geometry)
            decoded=(vertices,original[1])
            for chain in ARM_CHAINS:
                before=sample_intersection(world[:,chain][..., :3,3],original,read(folder/'manifest.json')['focal_px'])[0]
                after=sample_intersection(transforms[:,chain][..., :3,3],decoded,read(folder/'manifest.json')['focal_px'])[0]
                if np.any(after & ~before):
                    report['reason']='decoded_new_torso_penetration'
                    return report
        params['poses']=poses
        geometry['vertices_camera']=vertices
        if supported:
            geometry['joints_camera']=joints
            previous=archive(folder/'solved/transforms.npz')
            previous['transforms']=transforms
            save_result(folder,params,geometry,previous)
        else:
            params['transforms']=transforms
            np.savez_compressed(folder/'native_cache.npz',**params)
            np.savez(folder/'refined_geometry.npz',**geometry)
        report['applied']=True
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modes',nargs='+',choices=tuple(CHAINS))
    parser.add_argument('--partner',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    folder=Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report=main(folder,args.modes,args.partner,args.dry_run)
    print(json.dumps(report,indent=2),flush=True)
    if not args.dry_run:
        (folder/'limb_depth_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
