"""Align a sustained supported pose with visible pelvis, knees and head."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from reference_pose.apply_reach import apply_reach
from reference_pose.automatic_support import runs
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def knees_for_fixed_feet(hips, preferred, ankle, lengths):
    delta = ankle-hips
    axis = unit(delta)
    span = np.linalg.norm(delta, axis=-1)
    upper, lower = lengths.T
    along = (upper**2-lower**2+span**2)/(2.*span)
    radius = np.sqrt(np.maximum(upper**2-along**2, 0.))
    toward = preferred-hips
    pole = unit(toward-(toward*axis).sum(1)[:,None]*axis)
    return hips+along[:,None]*axis+radius[:,None]*pole, span


def refine(folder, evidence):
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    frames = params['source_frames']
    if len(frames)<5 or not np.array_equal(frames,tracks['source_frames']) or (folder/'pan_camera.npz').is_file():
        return {'applied': []}
    native = archive(folder/'native_cache.npz')
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    support = archive(folder/'support.npz')
    data = read(folder/'manifest.json')
    focal, center, fps = data['focal_px'],np.asarray(data['image_size'])/2,data['fps']
    world = motion['transforms']
    pos = world[..., :3, 3].astype(float)
    hips, knees, ankles = (pos[:, a] for a in ([68,73],[69,74],[70,75]))
    lengths = np.stack((np.linalg.norm(knees-hips,axis=2),np.linalg.norm(ankles-knees,axis=2)),axis=2)
    pivot = pos[:,2]
    face = pos[:,7]+world[:,7,:3,:3]@native['face_local'][0]
    chest = pos[:,[13,41]].mean(1)
    points = np.column_stack((hips.mean(1)[:,None], knees, chest[:,None],face[:,None]))
    base = project(points,focal,center)
    independent = tracks['xyc']
    target = np.stack((independent[:,[9,10],:2].mean(1),independent[:,11,:2],independent[:,12,:2],
                       independent[:,[5,6],:2].mean(1),independent[:,0,:2]),axis=1)
    raw = np.asarray([r['xy'] for r in read(folder/'observations.json')])
    prior = np.stack((raw[:,[11,12]].mean(1),raw[:,13],raw[:,14],raw[:,[5,6]].mean(1),raw[:,0]),axis=1)
    torso = np.linalg.norm(target[:,3]-target[:,0],axis=1)
    confidence = independent[:,[9,10,5,6,0],2].min(1)>.56
    confidence &= independent[:,[11,12],2].max(1)>.76
    conflict = np.linalg.norm(target[:,0]-base[:,0],axis=1)>.16*torso
    same_hips = np.linalg.norm(prior[:,0]-target[:,0],axis=1)<.19*torso
    same_head = np.linalg.norm(prior[:,4]-target[:,4],axis=1)<.17*torso
    planted = np.all(support['state']>0,axis=1)
    bent = ((unit(knees-hips)*unit(ankles-knees)).sum(2)<.56).any(1)
    up = support['ground_normal']
    upright = ((chest-hips.mean(1))@up) > .55*np.linalg.norm(chest-hips.mean(1),axis=1)
    window = planted & confidence & conflict & same_hips & same_head & bent & upright
    report, rejected = [], []
    for lo,hi in runs(window):
        if hi-lo<max(3,round(.085*fps)):
            continue
        ids = np.arange(lo,hi)
        axes = unit(pivot[ids])
        # With planted ankles, the observed knee is a demand for the bend
        # plane, not a translation or scaling of the lower leg.
        ray_xy = (target[ids,1:3]-center)/focal
        preferred = np.concatenate((ray_xy,np.ones((*ray_xy.shape[:2],1))),axis=2)*knees[ids,:,2:]
        fade = np.ones(len(ids))
        if lo:
            fade = np.minimum(fade,(ids-lo+1)/3)
        if hi<len(frames):
            fade = np.minimum(fade,(hi-ids)/3)
        fade = fade*fade*(3-2*fade)
        knee_quality = np.clip((independent[ids,11:13,2]-.5)/.36,0.,1.)
        preferred = knees[ids]+(fade[:,None]*knee_quality)[...,None]*(preferred-knees[ids])

        def forward(values):
            move = values[:,:3]
            turn = Rotation.from_rotvec(values[:,3,None]*axes).as_matrix()
            upper = np.einsum('nij,nkj->nki',turn,points[ids,3:]-pivot[ids,None])+pivot[ids,None]+move[:,None]
            bent_knee, span = knees_for_fixed_feet((hips[ids]+move[:,None]).reshape(-1,3),preferred.reshape(-1,3),
                                                   ankles[ids].reshape(-1,3),lengths[ids].reshape(-1,2))
            bent_knee = bent_knee.reshape(-1,2,3)
            coords = np.concatenate((points[ids,:1]+move[:,None],bent_knee,upper),axis=1)
            return coords,bent_knee,span.reshape(-1,2)

        def residual(flat):
            values = flat.reshape(len(ids),4)
            xyz, _, span = forward(values)
            diff = (project(xyz,focal,center)-target[ids])/np.maximum(torso[ids,None,None]*.075,5.)
            reach = np.maximum(span-lengths[ids].sum(2),0.)
            boundary = ([0] if lo else [])+([-1] if hi<len(frames) else [])
            weights = np.column_stack((np.ones(len(ids))*1.1,.63*knee_quality,np.ones(len(ids))*1.1,
                                       np.ones(len(ids))*1.05))
            return np.r_[(diff*weights[...,None]).ravel(),
                         (values/np.array([.17,.16,.12,.38])).ravel(),
                         (np.diff(values,n=2,axis=0)/np.array([.030,.025,.030,.10])).ravel(),
                         (values[boundary]/np.array([.095,.095,.095,.18])).ravel(),(reach/.001).ravel()]

        result = least_squares(residual,np.zeros(len(ids)*4),bounds=(-.50,.50),max_nfev=28)
        values = result.x.reshape(len(ids),4)
        values[:,:3] = np.clip(values[:,:3],-.18,.18)
        values *= fade[:,None]
        candidate,bent_knee,span = forward(values)
        old = np.linalg.norm(base[ids]-target[ids],axis=2)
        new = np.linalg.norm(project(candidate,focal,center)-target[ids],axis=2)
        if np.mean(new)>.76*np.mean(old) or np.any(span>lengths[ids].sum(2)+2.e-5):
            rejected.append(dict(frames=frames[ids].tolist(),image_error_px=[float(old.mean()),float(new.mean())]))
            continue
        fit = dict(shift=values[:,:3],knee=bent_knee,ankle=ankles[ids],rotvec=values[:,3,None]*axes)
        local = dict(poses=params['poses'][ids],translation=params['translation'][ids])
        pose, location = apply_reach(local,native,world[ids],fit,preserve_wrists=True)
        for j,i in enumerate(ids):
            set_world(pose[j],world_fk(pose[j],location[j],native),7,world[i,7,:3,:3],native)
        sys.path.insert(0,str(ENGINE))
        from reference_pose.native_surface import decoder,save_result,surface
        runtime = decoder(ENGINE,params,native)
        vertices,joints,refined = surface(runtime,pose,location)
        sole = np.union1d(support['sole_left'],support['sole_right'])
        initial_sole = shape['vertices_camera'][ids][:,sole]
        support_surface = initial_sole@up-support['ground_offset']
        near = support_surface < .017
        drift = np.linalg.norm(vertices[:,sole]-initial_sole,axis=2)[near].max(initial=0.)
        penetration = (vertices[:,sole]@up-support['ground_offset']).min()
        if drift>.002 or penetration<-.003:
            rejected.append(dict(frames=frames[ids].tolist(),sole_shift_mm=float(drift*1000)))
            continue
        params['poses'][ids],params['translation'][ids] = pose,location
        shape['vertices_camera'][ids],shape['joints_camera'][ids],world[ids] = vertices,joints,refined
        final = refined[..., :3, 3]
        final_face = final[:,7]+refined[:,7,:3,:3]@native['face_local'][0]
        final_points = np.column_stack((final[:,[68,73]].mean(1)[:,None],final[:,[69,74]],
                                        final[:,[13,41]].mean(1)[:,None],final_face[:,None]))
        final_error = np.linalg.norm(project(final_points,focal,center)-target[ids],axis=2)
        report.append(dict(frames=frames[ids].tolist(),mean_error_px=[float(old.mean()),float(final_error.mean())],
                           head_error_px=[float(old[:,4].mean()),float(final_error[:,4].mean())],
                           sole_shift_mm=float(drift*1000)))
    if report:
        save_result(folder,params,shape,motion)
    return {'applied':report,'rejected':rejected}


if __name__ == '__main__':
    directory, evidence = map(Path,sys.argv[1:])
    report = refine(directory,evidence)
    (directory/'supported_alignment_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
