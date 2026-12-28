"""Fit a camera-supported airborne arch while keeping the floor contacts fixed."""
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from pipeline.refine_flight_arch import curve
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.automatic_support import runs
from reference_pose.contact import two_bone
from reference_pose.grip import set_world, world_fk


CHAINS = [[68,69,70],[73,74,75],[13,14,15],[41,42,43]]
TRUNK = [1,2,3,4,5]


def refine(body, tracks):
    params = archive(body/'final_parameters.npz')
    native = archive(body/'native_cache.npz')
    support = archive(body/'support.npz')
    motion = archive(body/'solved/transforms.npz')
    geometry = archive(body/'solved/geometry.npz')
    m = read(body/'manifest.json')
    rt = np.asarray([row['xy'] for row in read(body/'observations.json')])
    vit = archive(tracks)
    if not np.array_equal(vit['source_frames'],params['source_frames']):
        raise ValueError('Trunk observations do not match the image sampling')
    world = motion['transforms']
    p = world[..., :3,3]
    normal, floor = support['ground_normal'], support['ground_offset']
    focal, center = m['focal_px'], np.asarray(m['image_size'])/2
    projection = lambda points: points[...,:2]*focal/points[...,2:]+center
    torso = p[:,4]-p[:,1]
    air = (support['state']==0).all(1)
    clear = ((p[:,[15,43]]@normal-floor)>.11).all(1)
    turning = abs(torso@normal) < .75*np.linalg.norm(torso,axis=-1)
    base_pixels = projection(p[:,1])
    observed = vit['xyc'][:,0]
    secondary = rt[:,[11,12]].mean(1)
    same = (abs(observed[:,1]-secondary[:,1])<8.) & (observed[:,2]>.7)
    close_sideways = abs(base_pixels[:,0]-observed[:,0]) < .12*focal*np.linalg.norm(torso,axis=-1)/p[:,1,2]+14.
    requested = air & clear & turning & same & close_sideways & (base_pixels[:,1]-observed[:,1]>12.)
    shifts = np.zeros(len(p))
    lateral = np.zeros(len(p))
    wrist_depth = np.zeros((len(p),2))
    planar_x = np.array([1.,0.,0.])-normal[0]*normal
    planar_x /= np.linalg.norm(planar_x)
    wrist_points = p[:,[15,43]]
    wrist_rays = wrist_points/np.linalg.norm(wrist_points,axis=-1,keepdims=True)
    estimated_elbows = projection(p[:,[14,42]])
    extension = np.zeros((len(p),3))
    axes = p[:,4]/np.linalg.norm(p[:,4],axis=-1,keepdims=True)
    poses = params['poses'].astype(float)
    translations = params['translation'].astype(float)

    def airborne_pose(i, distance, side, extension):
        seed = poses[i].copy()
        loc = translations[i]+normal*distance+planar_x*side
        for bone, angle in zip(TRUNK[1:4], extension):
            now = world_fk(seed,loc,native)
            set_world(seed,now,bone,Rotation.from_rotvec(axes[i]*angle).as_matrix()@now[bone,:3,:3],native)
        return seed, world_fk(seed,loc,native)

    requested[1:-1] |= requested[:-2]&requested[2:]&air[1:-1]&clear[1:-1]
    for lo,hi in runs(requested):
        if hi-lo < 4 or lo == 0 or hi == len(p):
            continue
        keys = np.arange(lo,hi)
        points = p[keys][:,CHAINS]
        start,mid,end = np.moveaxis(points,2,0)
        reach = np.linalg.norm(mid-start,axis=-1)+np.linalg.norm(end-mid,axis=-1)-.001
        relative = end-start
        component = relative@normal
        offset = np.linalg.norm(relative-component[...,None]*normal,axis=-1)
        fixed_up = component+np.sqrt(np.maximum(0.,reach**2-offset**2))
        max_up = fixed_up.min(1)
        bounds = np.tile([.27,.11,.65,.65,.65,.22,.22],len(keys))
        minimum = np.tile([0.,-.11,-.65,-.65,-.65,-.22,-.22],len(keys))
        observed_trunk = vit['xyc'][keys,:5,:2]
        observed_curve = curve(observed_trunk)
        endpoints = np.array(CHAINS)[:,2]
        limbs = np.array(CHAINS)[:,0]
        arm_joints = np.asarray(ARM_CHAINS).ravel()
        previous = world[lo-1:hi+1][:,arm_joints,:3,:3]
        original_steps = np.degrees(Rotation.from_matrix(
            (previous[1:]@previous[:-1].swapaxes(-1,-2)).reshape(-1,3,3)
        ).magnitude().reshape(len(previous)-1,2,3))
        arm_limit = original_steps.max(axis=(0,2))[None,:,None]+3.5
        cap = np.minimum(np.maximum(original_steps+6.,18.),arm_limit).reshape(len(previous)-1,-1)

        def residual(flat):
            move = flat.reshape(-1,7)
            extra = []
            arcs = []
            for row,i in enumerate(keys):
                _,sample = airborne_pose(i,move[row,0],move[row,1],move[row,2:5])
                goals = p[i,endpoints].astype(float)
                goals[2:] += wrist_rays[i]*move[row,5:,None]
                end_delta = np.linalg.norm(goals-sample[limbs,:3,3],axis=1)
                extra.append(np.maximum(0.,end_delta-reach[row])*2400.)
                pixels = projection(sample[TRUNK,:3,3])
                offset = pixels-observed_trunk[row]
                extra.append(offset[:,1]/6.)
                extra.append(offset[:,0]/12.)
                extra.append((curve(pixels)-observed_curve[row])/2.)
                arms = []
                for arm_index,(a,b,c) in enumerate(ARM_CHAINS):
                    upper, lower, elbow, _, _ = two_bone(*sample[[a,b,c],:3,3],goals[2+arm_index],
                                                      sample[a,:3,:3],sample[b,:3,:3])
                    arms.extend((upper,lower,world[i,c,:3,:3]))
                    extra.append((projection(elbow)-estimated_elbows[i,arm_index])/7.)
                arcs.append(arms)
            trajectory = np.concatenate((previous[:1],arcs,previous[-1:]))
            velocities = trajectory[1:]@trajectory[:-1].swapaxes(-1,-2)
            angular = np.degrees(Rotation.from_matrix(velocities.reshape(-1,3,3))
                                 .magnitude().reshape(cap.shape))
            extra.append((np.maximum(0.,angular-cap)/.85).ravel())
            changes = np.diff(np.pad(move,((1,1),(0,0))),n=2,axis=0)
            return np.r_[np.concatenate(extra),changes.ravel()/.044,
                         (move[:,2:5]/.34).ravel(), (move[[0,-1],:2]/.045).ravel(),
                         (move[:,5:]/.14).ravel(), (move[[0,-1],5:]/.025).ravel()]
        initial = np.zeros((len(keys),7))
        initial[:,0] = np.clip(max_up,.002,.045)
        fit = least_squares(residual,initial.ravel(),bounds=(minimum,bounds),max_nfev=45)
        value = fit.x.reshape(-1,7)
        shifts[keys] = value[:,0]
        extension[keys] = value[:,2:5]
        lateral[keys] = value[:,1]
        wrist_depth[keys] = value[:,5:]
    changed = shifts>.001
    if not changed.any():
        return dict(applied=False, reason="no_consistent_airborne_pelvis_lift")
    q = params['poses'].copy()
    root = params['translation'].copy()
    for i in np.flatnonzero(changed):
        root[i] += normal*shifts[i]+planar_x*lateral[i]
        q[i], _ = airborne_pose(i,shifts[i],lateral[i],extension[i])
        for a,b,c in CHAINS:
            now = world_fk(q[i],root[i],native)
            target = p[i,c].astype(float)
            if c in (15,43):
                hand = int(c==43)
                target += wrist_rays[i,hand]*wrist_depth[i,hand]
            first,second,_,_,_ = two_bone(*now[[a,b,c],:3,3],target,now[a,:3,:3],now[b,:3,:3])
            for branch,matrix in ((a,first),(b,second),(c,world[i,c,:3,:3])):
                set_world(q[i],world_fk(q[i],root[i],native),branch,matrix,native)
        set_world(q[i],world_fk(q[i],root[i],native),7,world[i,7,:3,:3],native)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE,params,native)
    mesh,joints,fitted = surface(runtime,q[changed],root[changed])
    posed = fitted[..., :3,3]
    goals = p[changed][:,[70,75,15,43]]
    aimed = goals.astype(float)
    aimed[:,2:] += wrist_rays[changed]*wrist_depth[changed,:,None]
    delta = np.linalg.norm(posed[:,[70,75,15,43]]-aimed,axis=-1)
    pixel_shift = np.linalg.norm(projection(posed[:,[15,43]])-projection(goals[:,2:]),axis=-1)
    projected = projection(posed[:,1])
    skin = archive(body/'skinning.npz')['weights']
    names = read(body/'skin_joint_names.json')
    torso_mesh = torso_faces(np.asarray(read(body/'topology.json')),skin,names)
    original_mesh = geometry['vertices_camera']
    before = forearm_inside_torso(world[changed],original_mesh[changed],torso_mesh,focal)
    after = forearm_inside_torso(fitted,mesh,torso_mesh,focal)
    composite = world.copy()
    composite[changed] = fitted
    first,last = np.flatnonzero(changed)[[0,-1]]
    process = slice(max(0,first-1),min(len(world),last+2))
    addition = [float(angular_steps(composite[process],chain).max()-angular_steps(world[process],chain).max())
                for chain in ARM_CHAINS]
    fits = [curve(projection(w[..., :3,3][:,TRUNK])).mean(1) for w in (world[changed],fitted)]
    before_y = base_pixels[changed,1]
    after_y = projected[:,1]
    measured_y = observed[changed,1]
    prior_error = float(np.abs(before_y-measured_y).mean())
    updated_error = float(np.abs(after_y-measured_y).mean())
    minimum_height = float((mesh@normal-floor).min())
    metrics = dict(frames=params['source_frames'][changed].tolist(),
                   pelvis_image_y_px=np.stack((before_y,after_y,measured_y),1).round(2).tolist(),
                   pelvis_projection_mae_px=[prior_error,updated_error],
                   spine_curvature_px=np.stack(fits,1).round(2).tolist(),
                   arm_step_increase_deg=addition, endpoint_shift_max_mm=float(delta.max()*1000),
                   surface_floor_distance_mm=minimum_height*1000,
                   wrist_screen_shift_px=float(pixel_shift.max()),
                   wrist_depth_mm=(1000*wrist_depth[changed]).round(1).tolist(),
                   lateral_shift_mm=(1000*lateral[changed]).round(1).tolist())
    if (delta.max() > .002 or pixel_shift.max() > 1.5 or minimum_height < .008 or np.any(after & ~before)
            or max(addition) > 5. or updated_error > .80*prior_error
            or (fits[1]-fits[0]).mean() < .3):
        return dict(applied=False,reason='surface_or_continuity_check',**metrics)
    params['poses'] = q
    params['translation'] = root
    geometry['vertices_camera'][changed] = mesh
    geometry['joints_camera'][changed] = joints
    motion['transforms'][changed] = fitted
    save_result(body,params,geometry,motion)
    return dict(applied=True,**metrics)


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    result = refine(folder,folder/'native77.npz')
    (folder/'flight_pelvis_report.json').write_text(json.dumps(result,indent=2),encoding='utf8')
