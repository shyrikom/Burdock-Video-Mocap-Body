"""Use a stable, visible face profile to hold the observed head orientation."""

import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.automatic_support import runs
from reference_pose.grip import set_world, world_fk
from reference_pose.head_tilt import directions, ear_landmarks
from reference_pose.head_profile import wrap
from reference_pose.resting_body import project, unit


def profile_fit(local, image, head, focal):
    """Fit relative landmark vectors, allowing for different facial proportions."""
    orientation = Rotation.from_matrix(head[:,:3,:3]).mean().as_matrix()
    position = np.median(head[:,:3,3],axis=0)
    # Weight the eye line separately from the nose and chin. Absolute image
    # location depends on the proportions and position of the target head.
    first = np.array([0,1,0,1,2])
    second = np.array([3,3,4,2,3])
    weights = np.array([1.,1.,.60,1.65,.75])[:,None]
    expected = image[:,first]-image[:,second]
    scale = np.median(np.linalg.norm(expected[:,0],axis=1))
    target = np.median(expected,axis=0)/scale

    def residual(rotation, origin, magnify):
        points = local @ rotation.T+origin
        pixels = points[:,:2]*focal/points[:,2:]
        return (magnify*(pixels[first]-pixels[second])/scale-target)*weights

    def objective(x):
        rot = Rotation.from_rotvec(x[:3]).as_matrix() @ orientation
        return np.r_[residual(rot,position,x[3]).ravel(),.16*x[:3],.25*(x[3]-1.)]

    fit = least_squares(objective,[0.,0.,0.,1.],bounds=([-.58]*3+[.70],[.58]*3+[1.22]))
    desired = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ orientation
    old = np.array([np.linalg.norm(residual(h[:3,:3],h[:3,3],fit.x[3])) for h in head])
    new = np.array([np.linalg.norm(residual(desired,h[:3,3],fit.x[3])) for h in head])
    return desired, float(np.median(old)*scale), float(np.median(new)*scale)


def restore_profile_motion(local, image, head, focal, up, fps, fade):
    """Recover a visible nod that was lost when the profile was held static."""
    orientation = head[:,:3,:3]
    base = Rotation.from_matrix(orientation).mean().as_matrix()
    span = Rotation.from_matrix(orientation@base.T).magnitude()
    if np.quantile(span,.9)>np.deg2rad(2.):
        return None
    axes = unit(np.cross(up,orientation[:,:,1]))

    def angles(rotations):
        points = local@rotations.transpose(0,2,1)+head[:,None,:3,3]
        return directions(project(points,focal,np.zeros(2)))

    initial = angles(orientation)
    observed = directions(image)
    bias = np.median(wrap(observed-initial),axis=0)
    error = wrap(observed-initial-bias)
    step = np.deg2rad(3.)
    derivative = wrap(angles(Rotation.from_rotvec(step*axes).as_matrix()@orientation)-initial)/step
    reliable = (abs(derivative).min(1)>.38) & (abs(error).max(1)<np.deg2rad(20.))
    demand = np.divide(error,derivative,out=np.zeros_like(error),where=abs(derivative)>.38)
    agrees = (demand[:,0]*demand[:,1]>0) & reliable
    if np.count_nonzero(agrees)<.4*len(head):
        return None
    # Different facial proportions bias absolute landmark angles by a
    # constant. The visible nose and eye must corroborate the change.
    target = np.sign(demand[:,0])*np.minimum(abs(demand).min(1),np.deg2rad(9.))
    weight = agrees*np.clip(abs(target)/np.deg2rad(2.5),0.,1.)
    count = len(head)
    curvature = diags([1.,-2.,1.],[0,1,2],shape=(count-2,count),format='csr')
    curve = spsolve((diags(weight+.075)+16.*(fps/25)**4*(curvature.T@curvature)).tocsc(),weight*target)
    curve *= fade
    adjusted = Rotation.from_rotvec(curve[:,None]*axes).as_matrix()@orientation
    corrected = wrap(observed-angles(adjusted)-bias)
    visible = (abs(target)>np.deg2rad(1.5)) & agrees
    if not visible.any() or abs(curve).max()<np.deg2rad(2.):
        return None
    before,after = [float(np.degrees(np.sqrt(np.mean(values[visible]**2)))) for values in (error,corrected)]
    if after>.85*before:
        return None
    return axes,curve,[before,after]


def refine(folder):
    params = archive(folder/'final_parameters.npz')
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    motion = archive(folder/'solved/transforms.npz')
    world = motion['transforms']
    frame_ids = params['source_frames']
    if len(frame_ids) < 8:
        return {'applied': []}
    obs = read(folder/'observations.json')
    if not np.array_equal(frame_ids,[row['frame'] for row in obs]):
        return {'applied': []}
    points = np.asarray([row['xy'] for row in obs])
    scores = np.asarray([row['scores'] for row in obs])
    manifest = read(folder/'manifest.json')
    fps, focal = manifest['fps'], manifest['focal_px']
    n = support['ground_normal']
    torso = world[:,4,:3,3]-world[:,1,:3,3]
    horizontal = abs(unit(torso)@n) < .48
    template = archive(folder/'seed_geometry.npz')
    ears = ear_landmarks(template)
    nose, chin = points[:,53], points[:,31]
    eye = (points[:,65:71].mean(1),points[:,59:65].mean(1))
    new_poses = params['poses'].copy()
    changed = np.zeros(len(frame_ids),bool)
    report, profiles = [], []
    for side in (0,1):
        ear = points[:,3+side]
        image = np.stack([nose,eye[side],eye[1-side],ear,chin],axis=1)
        features = (image[:,[0,1,2,4]]-ear[:,None]).reshape(len(frame_ids),-1)
        span = np.linalg.norm(nose-ear,axis=1)
        reliable = horizontal & (scores[:,3+side]-scores[:,4-side] > 1.1)
        reliable &= (scores[:,[31,53,60,66]].min(1)>4.2) & (span > 32)
        reliable &= abs(nose[:,0]-ear[:,0]) > .28*span
        reliable &= np.linalg.norm(eye[side]-eye[1-side],axis=1) < .29*span
        local = np.stack((native['face_local'][0],native['offsets'][10+side],
                          native['offsets'][11-side],ears[side],native['face_local'][1]))
        profiles.append((local[[0,1,3]],image[:,[0,1,3]],reliable))
        speed = np.linalg.norm(np.diff(features,axis=0),axis=1)/np.maximum(span[1:],1.)
        stable = np.minimum(np.r_[np.inf,speed],np.r_[speed,np.inf]) < .11*30./fps
        for lo,hi in runs(reliable & stable & ~changed):
            if hi-lo < max(8, round(.36*fps)):
                continue
            keys = np.arange(lo,hi)
            center = np.median(features[keys],axis=0)
            if np.quantile(np.linalg.norm(features[keys]-center,axis=1),.9) > .13*np.median(span[keys]):
                continue
            head = world[keys,7]
            absolute, old_error, new_error = profile_fit(local,image[keys],head,focal)
            correction = Rotation.from_matrix(absolute @ head[:,:3,:3].transpose(0,2,1)).as_rotvec()
            if new_error > .78*old_error or np.linalg.norm(correction,axis=1).max() > np.deg2rad(57.):
                continue
            fade = np.ones(len(keys))
            if lo:
                fade = np.minimum(fade,(keys-lo+1)/max(3,.18*fps))
            if hi < len(world):
                fade = np.minimum(fade,(hi-keys)/max(3,.18*fps))
            fade *= fade*(3.-2.*fade)
            for f, change in zip(keys, correction*fade[:,None]):
                for j, share in ((6,.22),(7,1.)):
                    rotation = Rotation.from_rotvec(share*change).as_matrix()@world[f,j,:3,:3]
                    set_world(new_poses[f],world_fk(new_poses[f],params['translation'][f],native),j,rotation,native)
            changed[keys] = True
            report.append(dict(frames=frame_ids[keys[[0,-1]]].tolist(),
                               profile_error_px=[old_error,new_error],
                               max_rotation_deg=float(np.degrees(np.linalg.norm(correction,axis=1)).max())))
    # The absolute profile established above can remove a gentle nod along
    # with the unreliable axes. Restore only the motion visible in the image.
    current = world[:,[6,7]].copy()
    for f in np.flatnonzero(changed):
        current[f] = world_fk(new_poses[f],params['translation'][f],native)[[6,7]]
    restored = np.zeros(len(frame_ids),bool)
    for local,image,reliable in profiles:
        for lo,hi in runs(reliable & ~restored):
            if hi-lo<max(14,round(.9*fps)):
                continue
            keys = np.arange(lo,hi)
            width = max(3.,.20*fps)
            fade = np.ones(len(keys))
            if lo:
                fade = np.minimum(fade,(keys-lo)/width)
            if hi<len(world):
                fade = np.minimum(fade,(hi-1-keys)/width)
            fit = restore_profile_motion(local,image[keys],current[keys,1],focal,n,fps,fade*fade*(3.-2.*fade))
            if fit is None:
                continue
            axes,curve,errors = fit
            for f,axis,angle in zip(keys,axes,curve):
                for j,share in ((6,.22),(7,1.)):
                    rotation = Rotation.from_rotvec(axis*angle*share).as_matrix()@current[f,j-6,:3,:3]
                    set_world(new_poses[f],world_fk(new_poses[f],params['translation'][f],native),j,rotation,native)
            restored[keys] = True
            changed[keys] = True
            report.append(dict(frames=frame_ids[keys[[0,-1]]].tolist(),method='visible_profile_motion',
                               profile_motion_error_deg=errors,max_rotation_deg=float(np.degrees(abs(curve).max()))))
    if report:
        sys.path.insert(0, str(ENGINE))
        from reference_pose.native_surface import decoder, save_result, surface
        runtime = decoder(ENGINE,params,native)
        geometry = archive(folder/'solved/geometry.npz')
        vertex, joints, transforms = surface(runtime,new_poses[changed],params['translation'][changed])
        params['poses'] = new_poses
        geometry['vertices_camera'][changed], geometry['joints_camera'][changed] = vertex, joints
        world[changed] = transforms
        save_result(folder,params,geometry,motion)
    return {'applied': report}


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report = refine(folder)
    (folder/'static_head_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
