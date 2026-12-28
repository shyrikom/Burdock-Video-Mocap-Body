"""Fit airborne spinal curvature without moving the pelvis or adding floor contacts."""
import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_reach import from_shoulder
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk


SPINE = [1,2,3,4,5]


def curve(points):
    delta = points[...,4,:]-points[...,0,:]
    length = np.linalg.norm(delta,axis=-1)
    cross = np.stack((-delta[...,1],delta[...,0]),axis=-1)/length[...,None]
    return np.einsum('...ij,...j->...i',points[...,1:4,:]-points[...,:1,:],cross)


def refine(body, tracks):
    params = archive(body/'final_parameters.npz')
    native = archive(body/'native_cache.npz')
    motion = archive(body/'solved/transforms.npz')
    shape = archive(body/'solved/geometry.npz')
    support = archive(body/'support.npz')
    witness = archive(tracks)
    frames = params['source_frames']
    assert np.array_equal(frames,witness['source_frames'])
    world = motion['transforms']
    m = read(body/'manifest.json')
    focal, center = m['focal_px'],np.asarray(m['image_size'])/2
    observed = witness['xyc'][:,np.asarray(SPINE)-1]
    normal, floor = support['ground_normal'], support['ground_offset']
    head_direction = world[:,4,:3,3]
    head_direction = head_direction/np.linalg.norm(head_direction,axis=1,keepdims=True)
    project = lambda a: a[...,:2]*focal/a[...,2:]+center
    base = project(world[..., :3,3][:,SPINE])
    incoming = curve(base)
    target = curve(observed[...,:2])
    feet_free = np.all(support['state']==0,axis=1)
    palm_room = np.clip(((world[..., :3,3][:,[15,43]]@normal-floor).min(1)-.11)/.23,0.,1.)
    # Both hands and feet should be airborne to move the spine with no new
    # root or contact solve. The torso must be in the main extension phase.
    body_axis = world[:,4,:3,3]-world[:,1,:3,3]
    sideways = abs(body_axis@normal) < .68*np.linalg.norm(body_axis,axis=1)
    shared = (observed[...,2].min(1)>.70) & ((target-incoming).max(1)>7.) & feet_free & sideways
    strength = np.zeros(len(frames))
    for start,end in runs(shared):
        if end-start >= 3:
            strength[start:end] = palm_room[start:end]
    if not strength.any():
        return {'applied': []}
    angles = np.zeros((len(frames),3))
    poses = params['poses'].copy()
    translations = params['translation']

    def bend(pose, location, ray, theta):
        q = pose.copy()
        for j, signed in zip((2,3,4), theta):
            actual = world_fk(q,location,native)
            matrix = Rotation.from_rotvec(ray*signed).as_matrix()@actual[j,:3,:3]
            set_world(q,actual,j,matrix,native)
        return q, world_fk(q,location,native)

    for i in np.flatnonzero(strength):
        goal = incoming[i]+strength[i]*(target[i]-incoming[i])
        baseline = base[i]

        def residual(theta):
            _,pose = bend(poses[i],translations[i],head_direction[i],theta)
            pixel = project(pose[SPINE,:3,3])
            return np.r_[(curve(pixel)-goal)/5.,(pixel[-1]-baseline[-1])/16.,theta/.26]

        fit = least_squares(residual,np.zeros(3),bounds=(-.5,.5),max_nfev=32)
        angles[i] = fit.x
    angles = gaussian_filter1d(angles,1.0,axis=0,mode='constant') * (strength>0)[:,None]
    changed = np.flatnonzero(np.linalg.norm(angles,axis=1)>.01)
    report = []
    for i in changed:
        source = world[i]
        t = translations[i]
        q, _ = bend(poses[i],t,head_direction[i],angles[i])
        for upper,lower,hand in ARM_CHAINS:
            original = source[[upper,lower,hand],:3,3]
            actual = world_fk(q,t,native)
            shoulder = actual[upper,:3,3]
            elbow, wrist = from_shoulder(*original, shoulder, source[upper,:3,2])
            for j,a,b in ((upper,original[1]-original[0],elbow-shoulder),
                          (lower,original[2]-original[1],wrist-elbow)):
                actual = world_fk(q,t,native)
                set_world(q,actual,j,between(a,b)@source[j,:3,:3],native)
            set_world(q,world_fk(q,t,native),hand,source[hand,:3,:3],native)
        set_world(q,world_fk(q,t,native),7,source[7,:3,:3],native)
        poses[i] = q
        evaluated = world_fk(q,t,native)
        after = curve(project(evaluated[SPINE,:3,3]))
        report.append(dict(frame=int(frames[i]),curvature_px=[float(a.mean()) for a in (incoming[i],after,target[i])]))
    if not len(changed):
        return {'applied': []}
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE,params,native)
    vertices,joints,fitted = surface(runtime,poses[changed],translations[changed])
    soles = np.union1d(support['sole_left'],support['sole_right'])
    mesh = shape['vertices_camera']
    sole_shift = np.linalg.norm(vertices[:,soles]-mesh[changed][:,soles],axis=-1).max()
    weights = archive(body/'skinning.npz')['weights']
    names = read(body/'skin_joint_names.json')
    torso = torso_faces(np.asarray(read(body/'topology.json')),weights,names)
    prior = forearm_inside_torso(world[changed],mesh[changed],torso,focal)
    collision = forearm_inside_torso(fitted,vertices,torso,focal)
    arm_indices = [15,43]
    wrist_shift = np.linalg.norm(project(fitted[..., :3,3][:,arm_indices])
                                 - project(world[changed][..., :3,3][:,arm_indices]),axis=-1)
    checked = world.copy()
    checked[changed] = fitted
    first,last = changed[[0,-1]]
    region = slice(max(0,first-1),min(len(world),last+2))
    angle_rise = max(angular_steps(checked[region],chain).max()-angular_steps(world[region],chain).max()
                     for chain in ARM_CHAINS)
    if (sole_shift > .0001 or (vertices@normal-floor).min() < -.005 or np.any(collision & ~prior)
            or wrist_shift.max() > .14*np.linalg.norm(base[changed,-1]-base[changed,0],axis=1).max()
            or angle_rise > 4.):
        return {'applied': [], 'reason': 'surface_or_continuity_check'}
    shape['vertices_camera'][changed] = vertices
    shape['joints_camera'][changed] = joints
    motion['transforms'][changed] = fitted
    params['poses'] = poses
    save_result(body,params,shape,motion)
    return {'applied': report, 'max_sole_shift_mm':float(sole_shift*1000)}


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    result = refine(folder,folder/'native77.npz')
    (folder/'flight_arch_report.json').write_text(json.dumps(result,indent=2),encoding='utf8')
