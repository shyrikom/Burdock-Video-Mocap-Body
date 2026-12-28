"""Fit neck, chest and arm trajectories to independent visible landmarks."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import median_filter
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from reference_pose.frame_fit import fit_frames
from pipeline.refine_limb_depth import archive, read
from reference_pose.arm_visibility import ARM_CHAINS
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.head_tilt import ear_landmarks
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def solve(folder, evidence):
    if any((folder/name).is_file() for name in ('floor_camera.npz','pan_camera.npz')):
        return {'applied': False}
    baseline = archive(folder/'solved/transforms.npz')
    params = archive(folder/'final_parameters.npz')
    if params.get('upper_motion_verified'):
        return {'applied': False}
    native = archive(folder/'native_cache.npz')
    track = archive(evidence)
    rows = read(folder/'observations.json')
    frames = params['source_frames']
    count = len(frames)
    if (count<8 or not np.array_equal(frames,track['source_frames'])
            or not np.array_equal(frames,[r['frame'] for r in rows])):
        return {'applied': False}
    support = archive(folder/'support.npz')
    world = baseline['transforms']
    pos = world[..., :3,3].astype(float)
    plane,up = float(support['ground_offset']),support['ground_normal']
    if np.min(pos[:,[15,43,69,74]]@up-plane)<.19:
        return {'applied': False, 'reason': 'hand_or_knee_support'}
    meta = read(folder/'manifest.json')
    center = np.asarray(meta['image_size'])/2
    scale = meta['image_size'][0]/640
    rate = meta['fps']/30
    def screen(points):
        return project(points,meta['focal_px'],center)/scale

    # The nose alone cannot distinguish a shifted head from one that turned.
    # Use the two eye guides and both ear attachment locations as well.
    template = archive(folder/'seed_geometry.npz')
    face_local = np.vstack((native['face_local'][0],native['offsets'][[10,11]],ear_landmarks(template)))
    face_local[1:3,1] += .010
    primary_ids = [0,1,2,3,4,5,6,7,9,8,10]
    dense_ids = [0,1,2,3,4,5,6,7,62,8,41]
    primary = np.asarray([r['xy'] for r in rows])[:,primary_ids]/scale
    dense = track['xyc'][:,dense_ids]
    image = dense[...,:2]/scale
    valid = np.isfinite(dense).all(2)&np.isfinite(primary).all(2)
    image = np.nan_to_num(image)
    primary = np.where(valid[...,None],primary,image)
    separation = np.linalg.norm(image-primary,axis=2)
    weight = np.where(valid,np.clip((dense[...,2]-.57)/.32,0.,1.),0.)
    weight *= np.clip((16-separation)/12.,0.,1.)
    if (weight[:,5:7]>.6).sum()<count:
        return {'applied': False, 'reason':'unconfirmed_shoulders'}
    target = .78*image+.22*primary
    body = pos[:,[5,7,13,41,14,15,42,43]]
    origin = pos[:,4]
    face_basis = face_local @ world[:,7,:3,:3].transpose(0,2,1)
    view = unit(pos[:,5])
    initial_neck_depth = ((pos[:,7]-pos[:,5])*view).sum(1)
    initial_head_depth = ((pos[:,7]-pos[:,4])*view).sum(1)
    eye_size = np.stack([np.linalg.norm(points[:,1]-points[:,2],axis=1)
                         for points in (image,primary)])
    eye_size = median_filter(eye_size,size=(1,3),mode='nearest')
    eye_trust = (weight[:,1:3].min(1)>.48) & (eye_size.min(0)>7)
    eye_turn = unit(face_basis[:,1]-face_basis[:,2])
    face_still_in_depth = (
        eye_trust[:-1] & eye_trust[1:]
        & (np.abs(np.diff(eye_size,axis=1)).max(0) < .055*eye_size[:,:-1].mean(0)/rate)
        & (np.linalg.norm(np.diff(eye_turn,axis=0),axis=1)<.11/rate)
    )
    arm_parts = np.column_stack((pos[:,14]-pos[:,13],pos[:,15]-pos[:,14],
                                 pos[:,42]-pos[:,41],pos[:,43]-pos[:,42])).reshape(count,4,3)
    width = 21
    temporal = np.minimum.reduce((weight[:-2],weight[1:-1],weight[2:]))
    native_face = np.concatenate((face_basis+pos[:,7,None],pos[:,[13,41,14,15,42,43]]),axis=1)
    base_xy = screen(native_face)
    native_error = base_xy-target
    if (np.quantile(np.linalg.norm(native_error[:,:7],axis=2)[weight[:,:7]>.55],.90)<3.
            and np.max(np.linalg.norm(np.diff(native_error[:,5:],n=2,axis=0)*temporal[:,5:,None],axis=2))<4.5):
        return {'applied': False, 'reason':'no_upper_body_discontinuity'}

    def geometry(values):
        matrices = Rotation.from_rotvec(values.reshape(-1,3)).as_matrix().reshape(count,7,3,3)
        trunk,neck,head = (matrices[:,i] for i in range(3))
        carry = (body-origin[:,None])@trunk.transpose(0,2,1)+origin[:,None]
        head_pos = carry[:,0]+(neck@(carry[:,1]-carry[:,0])[...,None])[...,0]
        face = face_basis@head.transpose(0,2,1)+head_pos[:,None]
        parts = (matrices[:,3:] @ (arm_parts@trunk.transpose(0,2,1))[...,None])[...,0]
        arms = carry[:,2:4,None]+np.cumsum(parts.reshape(count,2,2,3),axis=2)
        neck_depth = ((head_pos-carry[:,0])*view).sum(1)
        head_depth = ((head_pos-origin)*view).sum(1)
        return np.concatenate((face,carry[:,2:4],arms.reshape(count,4,3)),axis=1), matrices, neck_depth, head_depth

    def residual(flat, layout=False):
        values = flat.reshape(count,width)
        positions, _, neck_depth, head_depth = geometry(values)
        projected = screen(positions)
        difference = projected-target
        correction = projected-base_xy
        # Fit face position relative to shoulders as well as absolute image
        # space. A torso roll must not substitute for moving the neck.
        face_relative = difference[:,:5]-difference[:,5:7].mean(1)[:,None]
        local = np.column_stack(((difference*weight[...,None]/2.2).reshape(count,22),
                    (face_relative*weight[:,:5,None]/3.3).reshape(count,10),
                    (correction*(1-weight[...,None])/4).reshape(count,22),
                    values/np.repeat([.16,.33,.23,.40,.40,.40,.40],3),
                    # Facial landmarks constrain orientation and screen
                    # position. Keep neck depth close to the 3D capture,
                    # where perspective cannot resolve the ambiguity.
                    (neck_depth-initial_neck_depth)/.012,
                    (positions[:,7:,2]-native_face[:,7:,2])/.12))
        screen_accel = np.diff(difference,n=2,axis=0)*temporal[...,None]
        # Missing or disputed image points cannot define acceleration. The
        # surrounding accepted trajectory supplies the depth through the gap.
        arm_depth = np.diff(positions[:,7:,2]-positions[:,[5,5,6,6],2],n=2,axis=0)
        shoulder_depth = np.diff(positions[:,5:7,2]-origin[:,2,None],n=2,axis=0)
        depth_uncertainty = 1.-.6*temporal[:,7:]
        # When both detectors see the same apparent face size, prevent the
        # orientation search from using neck depth as a cheap translation.
        steady_depth = ((np.diff(head_depth)-.25*np.diff(initial_head_depth))
                         *face_still_in_depth*rate/.0035)
        motion = np.column_stack(((screen_accel/1.0).reshape(count-2,22),
                    (arm_depth*depth_uncertainty)/.035,shoulder_depth/.020,
                    np.diff(head_depth,n=2)/.002,
                    np.diff(values,n=2,axis=0)/np.repeat([.050,.075,.060,.14,.14,.14,.14],3)))*rate**2
        if not layout:
            return np.r_[local.ravel(),steady_depth,motion.ravel()]
        pattern = lil_matrix((local.size+steady_depth.size+motion.size,count*width),dtype=np.int8)
        start = 0
        for block, span in ((local,1),(steady_depth[:,None],2),(motion,3)):
            for i in range(len(block)):
                pattern[start:start+block.shape[1],width*i:width*(i+span)] = 1
                start += block.shape[1]
        return pattern.tocsr()

    initial = np.zeros(count*width)
    bounds = np.tile(np.repeat([.33,.62,.46,.65,.65,.65,.65],3),count)
    result = fit_frames(residual,initial,jac_sparsity=residual(initial,True),
                           bounds=(-bounds,bounds),max_nfev=60,ftol=.0002)
    points, rotations, _, _ = geometry(result.x.reshape(count,width))
    poses = params['poses'].copy()
    locations = params['translation']
    for i,pose in enumerate(poses):
        location = locations[i]
        trunk,neck,head = rotations[i,:3]
        set_world(pose,world_fk(pose,location,native),4,trunk@world[i,4,:3,:3],native)
        set_world(pose,world_fk(pose,location,native),5,neck@trunk@world[i,5,:3,:3],native)
        set_world(pose,world_fk(pose,location,native),7,head@world[i,7,:3,:3],native)
        for side,(shoulder,elbow,wrist) in enumerate(ARM_CHAINS):
            start = world_fk(pose,location,native)[shoulder,:3,3]
            mid,end = points[i,7+side*2:9+side*2]
            for bone,child,direction in ((shoulder,elbow,mid-start),(elbow,wrist,end-mid)):
                old = pos[i,child]-pos[i,bone]
                orientation = between(old,direction)@world[i,bone,:3,:3]
                set_world(pose,world_fk(pose,location,native),bone,orientation,native)
            set_world(pose,world_fk(pose,location,native),wrist,world[i,wrist,:3,:3],native)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    mesh = archive(folder/'solved/geometry.npz')
    vertices,joints,fitted = surface(decoder(ENGINE,params,native),poses,locations)
    visible_face = weight[:,:5]>.55

    def measure(transforms):
        p = transforms[..., :3,3]
        face = face_local@transforms[:,7,:3,:3].transpose(0,2,1)+p[:,7,None]
        xy = screen(np.concatenate((face,p[:,[13,41,14,15,42,43]]),axis=1))
        error = xy-target
        acc = np.linalg.norm(np.diff(error,n=2,axis=0)*temporal[...,None],axis=2)
        face_error = np.linalg.norm(error[:,:5]-error[:,5:7].mean(1)[:,None],axis=2)
        return [float(np.mean(face_error[visible_face])) if visible_face.any() else None,
                float(np.quantile(acc[:,5:7],.90)),float(np.quantile(acc[:,7:9],.90)),
                float(np.quantile(acc[:,9:11],.90)),float(np.mean(np.linalg.norm(error,axis=2)[weight>.55]))]

    before,after = measure(world),measure(fitted)
    def depth_jump(transforms):
        p = transforms[..., :3,3]
        depth = ((p[:,7]-p[:,4])*view).sum(1)
        return float(np.abs(np.diff(depth,n=2)).max()*1000)
    depth = [depth_jump(m) for m in (world,fitted)]
    sole_ids = np.union1d(support['sole_left'],support['sole_right'])
    drift = np.linalg.norm(vertices[:,sole_ids]-mesh['vertices_camera'][:,sole_ids],axis=2).max()
    names = ('face_relative_px','shoulder_accel_p90_px','left_arm_accel_p90_px',
             'right_arm_accel_p90_px','upper_landmark_px')
    report = {key:[a,b] for key,a,b in zip(names,before,after)}
    report['sole_displacement_mm'] = float(drift*1000)
    report['peak_head_depth_change_mm_per_frame2'] = depth
    if (drift>.001 or after[-1]>before[-1] or (before[0] is not None and after[0]>before[0]+.4)
            or depth[1]>max(8.,1.12*depth[0])
            or any(a>b+.35 for a,b in zip(after[1:4],before[1:4]))):
        return dict(applied=False,**report)
    params.update(poses=poses,upper_motion_verified=np.asarray(True))
    mesh.update(vertices_camera=vertices,joints_camera=joints)
    baseline['transforms'] = fitted
    save_result(folder,params,mesh,baseline)
    return dict(applied=True,**report)


if __name__=='__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'upper_motion_report.json').write_text(json.dumps(solve(folder,evidence),indent=2),encoding='utf-8')
