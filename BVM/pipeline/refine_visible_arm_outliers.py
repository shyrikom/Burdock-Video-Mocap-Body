"""Replace an isolated visible-arm tracking error using independent landmarks."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_visible_limb import fit_chain
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.grip import set_world, world_fk
from reference_pose.contact import between, mix_rotation
from reference_pose.limb_depth import project


def refine(folder, evidence):
    params = archive(folder/'final_parameters.npz')
    observed = archive(evidence)
    frames = params['source_frames']
    if len(frames)<5 or not np.array_equal(frames,observed['source_frames']):
        return {'applied': []}
    native = archive(folder/'native_cache.npz')
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    support = archive(folder/'support.npz')
    m = read(folder/'manifest.json')
    focal, center = m['focal_px'],np.asarray(m['image_size'])/2
    alternate = observed['xyc']
    camera = np.tile(np.eye(3),(len(frames),1,1))
    if (folder/'pan_camera.npz').is_file():
        camera = archive(folder/'pan_camera.npz')['to_common']
    world = motion['transforms']
    torso = np.linalg.norm(alternate[:,5:7,:2].mean(1)-alternate[:,9:11,:2].mean(1),axis=1)
    report = []
    runtime = None
    for side,chain in enumerate(ARM_CHAINS):
        root, elbow, hand = chain
        witness = alternate[:,[7+side,(62,41)[side]]]
        image = project(world[...,:3,3][:,[elbow,hand]]@camera,focal,center)
        error = np.linalg.norm(image-witness[...,:2],axis=2)
        delta = np.diff(image[:,1],axis=0)
        speed = np.linalg.norm(delta,axis=1)
        bounce = np.sum(delta[:-1]*delta[1:],axis=1)<-.45*speed[:-1]*speed[1:]
        spike = np.linalg.norm(np.diff(image[:,1],n=2,axis=0),axis=1)
        source_spike = np.linalg.norm(np.diff(witness[:,1,:2],n=2,axis=0),axis=1)
        trustworthy = (witness[1:-1,1,2]>.83)&(witness[1:-1,0,2]>.69)
        scale = torso[1:-1]
        candidate = bounce & trustworthy & (error[1:-1,1]>np.maximum(13.,.13*scale))
        candidate &= (spike>np.maximum(19.,.23*scale)) & (source_spike<.48*spike)
        candidate &= np.maximum(error[:-2,1],error[2:,1])<.092*scale
        for i in np.flatnonzero(candidate)+1:
            wrist_height = world[i-1:i+2,hand,:3,3]@support['ground_normal']-support['ground_offset']
            if wrist_height.min()<.20 or i<2 or i>len(frames)-3:
                continue
            if runtime is None:
                sys.path.insert(0,str(ENGINE))
                from reference_pose.native_surface import decoder,save_result,surface
                runtime = decoder(ENGINE,params,native)
                faces = torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],
                                   read(folder/'skin_joint_names.json'))
            ids = np.arange(i-2,i+3)
            aim = image[ids].copy()
            weights = np.full(aim.shape[:2],12.)
            aim[2] = witness[i,:,:2]
            weights[2] = [1.65,2.3]
            scratch = dict(params,poses=params['poses'].copy())
            guess = world.copy()
            # The bad exposure supplies neither depth nor forearm twist.
            # Keep the shoulder and use the two good poses as the depth prior.
            for parent, child in ((root,elbow),(elbow,hand)):
                initial = world[i,child,:3,3]-world[i,parent,:3,3]
                nearby = world[[i-1,i+1],child,:3,3]-world[[i-1,i+1],parent,:3,3]
                rotation = between(initial,nearby.mean(0))
                guess[i,child,:3,3] = guess[i,parent,:3,3]+rotation@initial
                guess[i,parent,:3,:3] = rotation@world[i,parent,:3,:3]
            fit_chain(scratch,native,guess,chain,ids,camera,focal,center,aim,weights,slice(2,3))
            pose = scratch['poses'][i]
            t = params['translation'][i]
            fitted = world_fk(pose,t,native)
            local_twist = fitted[elbow,:3,:3] @ mix_rotation(
                world[i-1,elbow,:3,:3].T@world[i-1,hand,:3,:3],
                world[i+1,elbow,:3,:3].T@world[i+1,hand,:3,:3],.5)
            set_world(pose,fitted,hand,local_twist,native)
            vertices,joints,matrices = surface(runtime,pose[None],t[None])
            pixels = project(matrices[0,[elbow,hand],:3,3]@camera[i],focal,center)
            new_error = np.linalg.norm(pixels[1]-witness[i,1,:2])
            new_spike = np.linalg.norm(image[i-1,1]+image[i+1,1]-2*pixels[1])
            baseline_mesh = shape['vertices_camera'][i:i+1]
            old_inside = forearm_inside_torso(world[i:i+1],baseline_mesh,faces,focal)
            inside = forearm_inside_torso(matrices,vertices,faces,focal)
            if new_error>.42*error[i,1] or new_spike>.54*spike[i-1] or np.any(inside & ~old_inside):
                continue
            soles = np.union1d(support['sole_left'],support['sole_right'])
            sole_shift = np.linalg.norm(vertices[:,soles]-baseline_mesh[:,soles],axis=2).max()
            if sole_shift>.0003:
                continue
            world[i],shape['vertices_camera'][i],shape['joints_camera'][i],params['poses'][i] = (
                matrices[0],vertices[0],joints[0],pose)
            report.append(dict(side=('left','right')[side],frame=int(frames[i]),
                               wrist_error_px=[float(error[i,1]),float(new_error)],
                               wrist_change_px=[float(spike[i-1]),float(new_spike)],sole_shift_mm=float(sole_shift*1000)))
    if report:
        save_result(folder,params,shape,motion)
    return {'applied':report}


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    result = refine(folder,evidence)
    (folder/'visible_arm_outliers_report.json').write_text(json.dumps(result,indent=2),encoding='utf8')
