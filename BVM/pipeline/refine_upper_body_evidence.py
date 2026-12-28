"""Restore observed chest turns and locate the head over the neck."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive,read
from reference_pose.arm_reach import from_shoulder
from reference_pose.arm_visibility import ARM_CHAINS,forearm_inside_torso,torso_faces
from reference_pose.contact import between,mix_rotation
from reference_pose.grip import set_world,world_fk
from reference_pose.head_tilt import ear_landmarks
from reference_pose.limb_depth import project


def upper_positions(poses,locations,native):
    return np.asarray([world_fk(pose,location,native) for pose,location in zip(poses,locations)])


def restore_arms(pose,location,native,old):
    for shoulder,elbow,wrist in ARM_CHAINS:
        current = world_fk(pose,location,native)
        base = old[[shoulder,elbow,wrist],:3,3]
        start = current[shoulder,:3,3]
        mid,end = from_shoulder(*base,start,old[shoulder,:3,2])
        upper = between(base[1]-base[0],mid-start)@old[shoulder,:3,:3]
        lower = between(base[2]-base[1],end-mid)@old[elbow,:3,:3]
        for joint,rotation in ((shoulder,upper),(elbow,lower),(wrist,old[wrist,:3,:3])):
            set_world(pose,world_fk(pose,location,native),joint,rotation,native)


def fit_neck(world,face,local,weights,focal,center,fps):
    count = len(world)
    change = np.zeros((count,3))
    nose_error = np.linalg.norm(project(world[:,7,:3,3]+world[:,7,:3,:3]@local[0],focal,center)-face[:,0],axis=1)
    for i in np.flatnonzero((weights[:,:3].min(1)>.34)&(nose_error>2.8)):
        head = world[i,7]
        neck = world[i,5,:3,3]
        offset = head[:3,3]-neck
        default = head[:3,:3]
        observed = face[i]
        weight = weights[i]
        span = max(15.,np.linalg.norm(observed[1]-observed[2])*1.8)

        def predict(x):
            # Face alignment supplies a head rotation in its own stage. Here
            # only the neck changes the head position, keeping that orientation.
            turn = Rotation.from_rotvec(x).as_matrix()
            xyz = local @ default.T + neck + turn@offset
            return project(xyz,focal,center)

        def terms(x):
            xy = predict(x)
            diff = (xy-observed)/span
            return np.r_[(diff*np.sqrt(weight[:,None])).ravel(),.65*x]

        old_error = np.linalg.norm(terms(np.zeros(3)))
        result = least_squares(terms,np.zeros(3),bounds=(-.22,.22),max_nfev=18)
        if np.linalg.norm(result.fun)<.84*old_error:
            change[i] = result.x
    # Filter correction estimates only. The original head and chest motion
    # is retained in the solved rotation and carries through to the result.
    return gaussian_filter1d(change,.75*fps/30.,axis=0,mode='nearest')


def fit_shoulder_line(world, reference, target, valid, focal, center, fps, pivot_joint=4,
                      centroid_weight=.62):
    """Fit shoulder span and tilt in the image, with the native turn as a prior."""
    positions = world[..., :3,3]
    delta = np.zeros((len(world),3))
    original = reference[:,pivot_joint,:3,:3] @ world[:,pivot_joint,:3,:3].transpose(0,2,1)
    prior = Rotation.from_matrix(original).as_rotvec()
    for i in np.flatnonzero(valid):
        points = positions[i,[13,41]]
        hip = project(positions[i,[68,73]],focal,center).mean(0)
        pivot = positions[i,pivot_joint]
        spread = max(25.,np.linalg.norm(target[i,0]-target[i,1]))
        tilt = target[i,0]-target[i,1]

        def error(angle):
            rotated = (points-pivot) @ Rotation.from_rotvec(angle).as_matrix().T+pivot
            screen = project(rotated,focal,center)
            width = screen[0]-screen[1]
            return np.r_[2.*(width-tilt)/spread,
                         centroid_weight*(screen.mean(0)-hip-target[i].mean(0))/spread,
                         .45*(angle-.5*prior[i])]
        fit = least_squares(error,np.zeros(3),bounds=(-.22,.22),max_nfev=18)
        if np.linalg.norm(error(fit.x))<.85*np.linalg.norm(error(np.zeros(3))):
            delta[i] = fit.x
    return gaussian_filter1d(delta,.6*fps/30.,axis=0,mode='nearest')


def refine(folder,evidence):
    params = archive(folder/'final_parameters.npz')
    tracks = archive(evidence)
    frames = params['source_frames']
    if len(frames)<5 or not np.array_equal(frames,tracks['source_frames']) or (folder/'pan_camera.npz').is_file():
        return {'applied':[]}
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    support = archive(folder/'support.npz')
    native = archive(folder/'native_cache.npz')
    original = native['transforms']
    if original.shape!=motion['transforms'].shape:
        return {'applied':[]}
    m = read(folder/'manifest.json')
    focal,center,fps = m['focal_px'],np.asarray(m['image_size'])/2,m['fps']
    world = motion['transforms']
    loc = params['translation']
    poses = params['poses'].copy()
    witness = tracks['xyc']
    target = witness[:,5:7,:2]-witness[:,9:11,:2].mean(1)[:,None]
    valid = witness[:,[5,6,9,10],2].min(1)>.74
    hands_near_floor = ((world[...,:3,3][:,[15,43]]@support['ground_normal']
                        -support['ground_offset'])<.24).any(1)
    valid &= ~hands_near_floor

    def shoulder_error(matrix):
        points = matrix[..., :3,3]
        hips = project(points[:,[68,73]],focal,center).mean(1)
        shoulders = project(points[:,[13,41]],focal,center)
        return np.linalg.norm(shoulders-hips[:,None]-target,axis=2)

    base_error = shoulder_error(world)
    after_body = world
    shoulder_result = None
    if valid.sum()>=max(5,len(world)//2):
        strength = gaussian_filter1d(valid.astype(float),1.25,mode='nearest')*(~hands_near_floor)
        for gain in (.86,.55):
            trial = poses.copy()
            for i in np.flatnonzero(strength>.1):
                pose = trial[i]
                for joint in (2,3,4,12,40):
                    rot = mix_rotation(world[i,joint,:3,:3],original[i,joint,:3,:3],gain*strength[i])
                    set_world(pose,world_fk(pose,loc[i],native),joint,rot,native)
                restore_arms(pose,loc[i],native,world[i])
                set_world(pose,world_fk(pose,loc[i],native),7,world[i,7,:3,:3],native)
            current = upper_positions(trial,loc,native)
            error = shoulder_error(current)
            if error[valid].mean()<.94*base_error[valid].mean():
                shoulder_result = [float(base_error[valid].mean()),float(error[valid].mean())]
                after_body = current
                poses = trial
                break
        if shoulder_result is None:
            correction = fit_shoulder_line(world,original,target,valid,focal,center,fps)
            trial = poses.copy()
            for i in np.flatnonzero(valid & (np.linalg.norm(correction,axis=1)>.012)):
                pose = trial[i]
                chest = Rotation.from_rotvec(correction[i]).as_matrix()@world[i,4,:3,:3]
                set_world(pose,world_fk(pose,loc[i],native),4,chest,native)
                restore_arms(pose,loc[i],native,world[i])
                set_world(pose,world_fk(pose,loc[i],native),7,world[i,7,:3,:3],native)
            current = upper_positions(trial,loc,native)
            def line_error(matrices):
                xy = project(matrices[...,:3,3][:,[13,41]],focal,center)
                return np.linalg.norm((xy[:,0]-xy[:,1])-(target[:,0]-target[:,1]),axis=1)[valid].mean()
            line_before,line_after = map(line_error,(world,current))
            if line_after<.87*line_before and shoulder_error(current)[valid].mean()<1.08*base_error[valid].mean():
                shoulder_result = [float(line_before),float(line_after)]
                after_body,poses = current,trial

    face = witness[:,[0,1,2,3,4,77],:2]
    weight = np.clip((witness[:,[0,1,2,3,4,77],2]-.52)/.40,0.,1.)
    # The far ear is unreliable in a side view, even if the network supplies
    # a confident point. A short projected eye span identifies these frames.
    ear_span = np.linalg.norm(face[:,3]-face[:,4],axis=1)
    view_nose = np.linalg.norm(face[:,3:5]-face[:,:1],axis=2)
    face_profile = np.linalg.norm(face[:,1]-face[:,2],axis=1)<.4*view_nose.max(1)
    far = np.argmin(weight[:,3:5],axis=1)
    weight[np.flatnonzero(face_profile),3+far[face_profile]] *= .14
    weight *= np.array([2.,1.,1.,.75,.75,.30])
    weight[:,3:5] *= np.clip(ear_span[:,None]/9.,.55,1.)
    local = np.vstack((native['face_local'][0],native['offsets'][[10,11]],
                       ear_landmarks(archive(folder/'seed_geometry.npz')),native['face_local'][1]))
    local[1:3,1] += .010
    corrections = fit_neck(after_body,face,local,weight,focal,center,fps)
    used = np.linalg.norm(corrections,axis=1)>.025
    for i in np.flatnonzero(used):
        neck = Rotation.from_rotvec(corrections[i]).as_matrix()
        pose = poses[i]
        set_world(pose,world_fk(pose,loc[i],native),5,neck@after_body[i,5,:3,:3],native)
        set_world(pose,world_fk(pose,loc[i],native),7,after_body[i,7,:3,:3],native)
    if not used.any() and shoulder_result is None:
        return {'applied':[]}
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    vertices,joints,fitted = surface(decoder(ENGINE,params,native),poses,loc)
    soles = np.union1d(support['sole_left'],support['sole_right'])
    sole_shift = np.linalg.norm(vertices[:,soles]-shape['vertices_camera'][:,soles],axis=2).max()
    faces = torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],
                       read(folder/'skin_joint_names.json'))
    before = forearm_inside_torso(world,shape['vertices_camera'],faces,focal)
    after = forearm_inside_torso(fitted,vertices,faces,focal)
    body_drift = np.linalg.norm(fitted[..., :3,3][:,[15,43]]-world[..., :3,3][:,[15,43]],axis=2).max()
    if np.any(after & ~before) or sole_shift>.0004 or body_drift>.035:
        return {'applied':[],'reason':'contact_or_arm_check','wrist_drift_mm':float(body_drift*1000)}
    wrists = witness[:,[62,41]]
    reliable = wrists[...,2]>.82
    if reliable.any():
        wrist_error = [np.linalg.norm(project(a[..., :3,3][:,[15,43]],focal,center)
                                     -wrists[...,:2],axis=2)[reliable] for a in (world,fitted)]
        if np.mean(wrist_error[1]-wrist_error[0])>1.25:
            return {'applied':[],'reason':'wrist_projection_regression',
                    'wrist_error_px':[float(x.mean()) for x in wrist_error]}
    def nose_error(transforms):
        head = transforms[:,7]
        xy = project(head[:,:3,3]+head[:,:3,:3]@local[0],focal,center)
        return float(np.linalg.norm(xy-face[:,0],axis=1).mean())
    head_error = [nose_error(a) for a in (world,fitted)]
    if head_error[1]>head_error[0]+.35:
        return {'applied':[],'reason':'nose_projection','head_error_px':head_error}
    params['poses'] = poses
    shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = vertices,joints,fitted
    save_result(folder,params,shape,motion)
    return dict(applied=frames[used].tolist(),shoulder_error_px=shoulder_result,head_error_px=head_error,
                fixed_sole_shift_mm=float(sole_shift*1000),wrist_drift_mm=float(body_drift*1000))


def refine_shoulder_tilt(folder, evidence):
    """Use the visible shoulder line during upright turns with a visible face."""
    params = archive(folder/'final_parameters.npz')
    if params.get('shoulder_tilt_rechecked',False):
        return {'applied': [], 'reason': 'already_checked'}
    data = archive(evidence)
    if not np.array_equal(params['source_frames'], data['source_frames']):
        return {'applied': []}
    motion = archive(folder/'solved/transforms.npz')
    world = motion['transforms']
    pos = world[..., :3,3]
    marks = data['xyc']
    other = np.asarray([r['xy'] for r in read(folder/'observations.json')])
    m = read(folder/'manifest.json')
    f,c = m['focal_px'],np.asarray(m['image_size'])/2
    up = archive(folder/'support.npz')['ground_normal']
    spine = pos[:,4]-pos[:,1]
    valid = (spine@up>.76*np.linalg.norm(spine,axis=1)) & (marks[:,[5,6],2].min(1)>.8)
    def direction(pair):
        span = pair[:,0]-pair[:,1]
        return np.arctan2(span[:,1],span[:,0])
    def wrap(a):
        return np.arctan2(np.sin(a),np.cos(a))
    xy = marks[:,[5,6],:2]
    visible = np.linalg.norm(xy[:,0]-xy[:,1],axis=1)>.105*np.linalg.norm(marks[:,0,:2]-marks[:,13:15,:2].mean(1),axis=1)
    valid &= visible & (np.abs(wrap(direction(xy)-direction(other[:,[5,6]])))<.12)
    target = direction(xy)
    error = wrap(target-direction(project(pos[:,[13,41]],f,c)))
    if np.count_nonzero(valid & (abs(error)>.08))<3:
        return {'applied': []}
    angles = gaussian_filter1d(np.where(valid,np.clip(error,-.22,.22),0.),max(.5,.025*m['fps']),mode='nearest')
    native = archive(folder/'native_cache.npz')
    loc = params['translation']
    poses = params['poses'].copy()
    for i in np.flatnonzero(abs(angles)>.009):
        pose = poses[i]
        chest = world[i,4]
        axis = chest[:3,3]/np.linalg.norm(chest[:3,3])
        for gain in (1.,.5,.25):
            candidate = params['poses'][i].copy()
            set_world(candidate,world[i],4,Rotation.from_rotvec(axis*angles[i]*gain).as_matrix()@chest[:3,:3],native)
            restore_arms(candidate,loc[i],native,world[i])
            fk = world_fk(candidate,loc[i],native)
            set_world(candidate,fk,7,world[i,7,:3,:3],native)
            if np.max(np.linalg.norm(fk[[15,43],:3,3]-pos[i,[15,43]],axis=1)) < .006:
                pose[:]=candidate
                break
    changed=np.flatnonzero(np.any(poses!=params['poses'],axis=(1,2,3)))
    if not len(changed):
        return {'applied': []}
    shape = archive(folder/'solved/geometry.npz')
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    vertices,joints,fitted=surface(decoder(ENGINE,params,native),poses,loc)
    diff=wrap(target-direction(project(fitted[..., :3,3][:,[13,41]],f,c)))
    before,after=[float(np.rad2deg(np.abs(a[valid]).mean())) for a in (error,diff)]
    if not np.isfinite(after) or after>before*.90:
        return {'applied': []}
    params['shoulder_tilt_rechecked']=np.asarray(True)
    params['poses']=poses
    shape['vertices_camera'],shape['joints_camera'],motion['transforms']=vertices,joints,fitted
    save_result(folder,params,shape,motion)
    return dict(applied=params['source_frames'][changed].tolist(),shoulder_line_deg=[before,after])


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:3])
    if '--tilt' in sys.argv[3:]:
        (folder/'shoulder_tilt_report.json').write_text(json.dumps(refine_shoulder_tilt(folder,evidence),indent=2))
        sys.exit(0)
    (folder/'upper_body_evidence_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
