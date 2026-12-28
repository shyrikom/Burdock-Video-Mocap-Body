"""Reconstruct arm poses at repeated source exposures while retaining real samples."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_phase import repeated_exposures
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces


def refine(body):
    exposure = archive(body/'exposure_distance.npz')
    repeats = repeated_exposures(exposure['distance'])
    if not len(repeats):
        return {'applied':False,'reason':'no_repeated_exposure'}
    params = archive(body/'final_parameters.npz')
    clock = np.arange(len(params['poses']))
    if (len(exposure['distance']) != len(clock)-1
            or not np.array_equal(exposure['source_frames'],params['source_frames'])):
        raise ValueError('Exposure measurements and animation use different frame grids')
    groups = np.split(clock,np.flatnonzero(~np.isin(clock[1:],repeats))+1)
    moments = np.asarray([group.mean() for group in groups])
    active = np.unique(np.concatenate([group for group in groups if len(group)>1]))
    motion = archive(body/'solved/transforms.npz')
    geometry = archive(body/'solved/geometry.npz')
    support = archive(body/'support.npz')
    mesh = geometry['vertices_camera']
    world = motion['transforms']
    shape = read(body/'manifest.json')
    focal = shape['focal_px']
    observations = read(body/'observations.json')
    observed = np.asarray([row['xy'] for row in observations])
    center = np.asarray(shape['image_size'])/2
    torso_scale = np.median(np.linalg.norm(observed[:,[5,6]].mean(1)-observed[:,[11,12]].mean(1),axis=-1))
    if torso_scale < 30.:
        return {'applied':False,'reason':'actor_too_small'}
    poses = params['poses'].copy()
    weights = archive(body/'skinning.npz')['weights']
    joints = read(body/'skin_joint_names.json')
    normal,floor = support['ground_normal'],support['ground_offset']
    backups = []
    for label,chain in zip(('Left','Right'),ARM_CHAINS):
        hand_columns = [i for i,name in enumerate(joints) if name.startswith(label+'Hand')]
        hand = np.flatnonzero(weights[:,hand_columns].sum(1)>.75)
        allowed = active[(mesh[active][:,hand]@normal-floor).min(1)>.06]
        backups.append(allowed)
        for bone in np.asarray(chain)-1:
            local = np.asarray([Rotation.from_matrix(poses[group,bone]).mean().as_matrix() for group in groups])
            curve = RotationSpline(moments,Rotation.from_matrix(local))
            poses[allowed,bone] = curve(allowed).as_matrix()
    active = np.union1d(*backups)
    if not len(active):
        return {'applied':False,'reason':'protected_ground_contact'}
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    vertices,points,transforms = surface(decoder(ENGINE,params,archive(body/'native_cache.npz')),
                                        poses[active],params['translation'][active])
    faces = torso_faces(np.asarray(read(body/'topology.json')),weights,joints)
    old_overlap = forearm_inside_torso(world[active],mesh[active],faces,focal)
    new_overlap = forearm_inside_torso(transforms,vertices,faces,focal)
    solids = np.union1d(support['sole_left'],support['sole_right'])
    sole_change = float(np.linalg.norm(vertices[:,solids]-mesh[active][:,solids],axis=-1).max())
    updated = world.copy()
    updated[active] = transforms
    arms = {}
    for label,chain in zip(('left','right'),ARM_CHAINS):
        wrist = [w[..., :3,3][:,chain[-1]] for w in (world,updated)]
        image = [p[:,:2]*focal/p[:,2:]+center for p in wrist]
        velocity = [np.linalg.norm(np.diff(p,axis=0),axis=-1).sum() for p in image]
        accel = [float(np.percentile(np.linalg.norm(np.diff(p,n=2,axis=0),axis=-1),95)) for p in image]
        step = [float(angular_steps(w,chain).max()) for w in (world,updated)]
        displacement = float(np.linalg.norm(image[1]-image[0],axis=-1).max())
        if (accel[1]>accel[0]+.1 or step[1]>step[0]+3. or not .89*velocity[0]<=velocity[1]<=1.09*velocity[0]
                or displacement>.28*torso_scale):
            return {'applied':False,'reason':'motion_or_projection_check','side':label,
                    'wrist_screen_delta_px':displacement,'wrist_accel_p95_px':accel,'angular_step_deg':step}
        arms[label]=dict(wrist_screen_delta_px=displacement,wrist_accel_p95_px=accel,
                         path_length_px=[float(v) for v in velocity])
    if (sole_change>.0001 or np.any(new_overlap & ~old_overlap)
            or (vertices@normal-floor).min() < min(-.002,(mesh[active]@normal-floor).min()-.001)):
        return {'applied':False,'reason':'evaluated_surface_check'}
    params['poses'] = poses
    geometry['vertices_camera'][active] = vertices
    geometry['joints_camera'][active] = points
    motion['transforms'][active] = transforms
    save_result(body,params,geometry,motion)
    return dict(applied=True,arms=arms,source_frames=params['source_frames'][active].tolist(),
                sole_shift_mm=sole_change*1000)


if __name__ == '__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report = refine(body)
    (body/'arm_exposure_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
