"""Recover body and swing trajectories around verified foot contacts."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from pipeline.refine_jump_feet import axis_landmarks
from reference_pose.apply_reach import apply_reach
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def flexion(span, lengths):
    upper, lower = lengths[..., 0], lengths[..., 1]
    cosine = (span**2-upper**2-lower**2)/(2*upper*lower)
    return np.arccos(np.clip(cosine,-.9999,.9999))


def fit(folder, evidence):
    params = archive(folder/'final_parameters.npz')
    if params.get('body_motion_verified') or any(
            (folder/name).is_file() for name in ('floor_camera.npz','pan_camera.npz')):
        return {'applied': False}
    data = archive(evidence)
    frames = params['source_frames']
    count = len(frames)
    if count < 8 or not np.array_equal(frames, data['source_frames']):
        return {'applied': False}
    meta = read(folder/'manifest.json')
    motion = archive(folder/'solved/transforms.npz')
    world = motion['transforms']
    pos = world[..., :3, 3].astype(float)
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    shape = archive(folder/'solved/geometry.npz')
    fps = meta['fps']
    center = np.asarray(meta['image_size'])/2
    scale = meta['image_size'][0]/640.
    def screen(points):
        return project(points,meta['focal_px'],center)/scale

    # Nose, shoulders, hips, knees and wrists. Two independent observations
    # must agree before a fast change can drive the body solve.
    tracks = data['xyc'][:,[0,5,6,9,10,11,12,62,41]]
    primary = np.asarray([r['xy'] for r in read(folder/'observations.json')])/scale
    alt = primary[:,[0,5,6,11,12,13,14,9,10]]
    obs = tracks[:,:,:2]/scale
    if not np.isfinite(tracks).all() or not np.isfinite(alt).all():
        return {'applied':False, 'reason':'missing_landmarks'}
    weight = np.clip((tracks[:,:,2]-.52)/.32,0,1)*np.clip((18-np.linalg.norm(alt-obs,axis=2))/13,0,1)
    if (weight[:,1:5]>.6).sum() < count*2:
        return {'applied':False, 'reason':'insufficient_body_evidence'}
    target = .78*obs+.22*alt
    shoulder_axis = obs[:,1]-obs[:,2]
    shoulder_width = np.linalg.norm(shoulder_axis,axis=1)
    shoulder_normal = np.column_stack((-shoulder_axis[:,1],shoulder_axis[:,0])) / np.maximum(shoulder_width[:,None],1.)
    shoulder_weight = weight[:,1:3].min(1)*np.clip((shoulder_width-10)/15,0,1)
    hip,knee,ankle = (pos[:,ids] for ids in ([68,73],[69,74],[70,75]))
    lengths = np.stack((np.linalg.norm(knee-hip,axis=2),np.linalg.norm(ankle-knee,axis=2)),axis=2)
    leg_length = lengths.sum(axis=2)
    up = support['ground_normal']
    plane = float(support['ground_offset'])
    forward = unit(np.array([0.,0.,1.])-up[2]*up)
    frame_rate = fps/30
    torso_axis = unit(pos[:,4]-pos[:,1])
    if (np.min(torso_axis@up)<.65 or np.min(pos[:,[15,43,69,74]]@up-plane)<.14
            or (support['state']>0).sum()<4):
        return {'applied': False, 'reason': 'no_upright_support'}
    leg_ids = [69,74,70,75]
    depth_before = abs(np.diff(pos[:,leg_ids]@forward,n=2,axis=0)).max()
    # The shoe projection can move the root and add visible bounce. For an
    # already stable floor solve, only the knees and swing feet are adjustable.
    refit_body = bool(params.get('shoe_projection_refined',False))
    if not refit_body and depth_before*frame_rate**2<.07:
        return {'applied': False, 'reason': 'no_depth_discontinuity'}
    sole = [shape['vertices_camera'][:,support['sole_'+side]] for side in ('left','right')]
    height = np.column_stack([(cloud@up-plane).min(axis=1) for cloud in sole])
    shoe_ids = np.array([[13,17,15],[14,20,18]])
    shoe_tracks = data['xyc'][:,shoe_ids]
    shoe_obs = shoe_tracks[...,:2]/scale
    alternate = primary[:,[[15,19,17],[16,22,20]]]
    shoe_visible = np.isfinite(shoe_tracks).all(axis=3) & np.isfinite(alternate).all(axis=3)
    shoe_obs = np.nan_to_num(shoe_obs, nan=0., posinf=0., neginf=0.)
    alternate = np.where(shoe_visible[...,None], alternate, shoe_obs)
    shoe_weight = np.where(shoe_visible, np.clip((shoe_tracks[...,2]-.57)/.28,0,1), 0.)
    shoe_weight *= np.clip((17-np.linalg.norm(shoe_obs-alternate,axis=3))/12,0,1)
    trusted_shoe = shoe_weight>.65
    if trusted_shoe.sum()<count:
        return {'applied': False, 'reason': 'insufficient_shoe_evidence'}
    shoe = np.stack([axis_landmarks(ankle[:,side],pos[:,71+5*side],cloud)
                     for side,cloud in enumerate(sole)], axis=1)
    shoe = np.concatenate((ankle[:,:,None],shoe),axis=2)
    # Keep existing heel, sole and toe anchors. Also protect a visibly quiet
    # contact if the classifier missed it. A moving sole retains its height.
    speed = np.linalg.norm(np.diff(shoe_obs[:,:,1:],axis=0),axis=-1)
    quiet = np.zeros_like(shoe_weight[:,:,1:], dtype=bool)
    quiet[1:-1] = (speed[:-1]<1.8*30/fps) & (speed[1:]<1.8*30/fps)
    fixed = (support['state']>0) | ((height<.009) & (quiet & (shoe_weight[:,:,1:]>.7)).any(2))
    across = unit(np.cross(up,forward))
    ground_axes = np.stack((across, forward))
    nose_offset = world[:,7,:3,:3]@native['face_local'][0]
    upper_ids = [7,13,41,15,43]
    upper = pos[:,upper_ids]
    pivot = pos[:,2]
    ray = unit(pivot)
    native_hip = native['transforms'][:,1,:3,3]
    def points(values):
        shift = values[:,:3]
        lean = Rotation.from_rotvec(ray*values[:,3,None]).as_matrix()
        chest = (upper-pivot[:,None])@lean.transpose(0,2,1)+pivot[:,None]+shift[:,None]
        chest[:,0]+=nose_offset
        start = hip+shift[:,None]
        foot_delta = (values[:,6:].reshape(count,2,2)@ground_axes) * (~fixed[...,None])
        feet = ankle+foot_delta
        mid, span = knees_for_fixed_feet(start.reshape(-1,3), (knee+shift[:,None]).reshape(-1,3),
                                         feet.reshape(-1,3), lengths.reshape(-1,2))
        axis = unit(feet-start)
        swivel = Rotation.from_rotvec((axis*values[:,4:6,None]).reshape(-1,3)).as_matrix().reshape(count,2,3,3)
        mid = start+np.einsum('nsij,nsj->nsi',swivel,mid.reshape(count,2,3)-start)
        return np.concatenate((chest[:,:3],start,mid,chest[:,3:]),axis=1),mid,span.reshape(count,2),feet
    # Check accelerations against the actor over three consecutive frames.
    # Differencing the observed path preserves genuine fast steps and rebounds.
    body_weight = weight[:,1:5].min(1)
    temporal_weight = np.minimum.reduce((body_weight[:-2],body_weight[1:-1],body_weight[2:]))
    knee_weight = np.minimum.reduce((weight[:-2,5:7],weight[1:-1,5:7],weight[2:,5:7]))
    shoe_temporal_weight = np.minimum.reduce((shoe_weight[:-2],shoe_weight[1:-1],shoe_weight[2:]))
    free_transition = ~(fixed[:-2] & fixed[1:-1] & fixed[2:])
    base_bend = flexion(np.linalg.norm(ankle-hip,axis=2), lengths)
    bend_accel = np.diff(base_bend,n=2,axis=0)*frame_rate**2
    # Near full reach a few millimetres can produce a large hinge-angle change.
    # Let the pelvis share the load on these frames even if the preceding
    # solver left the torso in a good position.
    bend_target = np.zeros_like(bend_accel)
    images = (np.stack((target[:,3:5],target[:,5:7],shoe_obs[:,:,0]),axis=2),
              np.stack((alt[:,3:5],alt[:,5:7],alternate[:,:,0]),axis=2))
    image_bend = []
    for image in images:
        thigh_image = image[:,:,1]-image[:,:,0]
        shin_image = image[:,:,2]-image[:,:,1]
        cross = thigh_image[...,0]*shin_image[...,1]-thigh_image[...,1]*shin_image[...,0]
        image_bend.append(np.abs(np.arctan2(cross,(thigh_image*shin_image).sum(axis=2))))
    observed_a,observed_b = (np.diff(a,n=2,axis=0)*frame_rate**2 for a in image_bend)
    agrees = (observed_a*observed_b>0) & (np.abs(observed_a-observed_b)<.16) & (knee_weight>.45)
    bend_target[agrees] = np.clip(.5*(observed_a+observed_b)[agrees],-.24,.24)
    near_straight = np.minimum.reduce((base_bend[:-2],base_bend[1:-1],base_bend[2:]))<.50
    bend_excess = np.abs(bend_accel-bend_target)
    pop = near_straight & (bend_excess>.25)
    bend_weight = np.where(near_straight,np.clip(bend_excess/.16,.6,3.),.30)
    body_columns = 0 if refit_body or pop.any() else 4
    width = 10-body_columns

    def parameters(flat):
        return np.pad(flat.reshape(count,width),((0,0),(body_columns,0)))

    def residual(flat, pattern=False):
        values = parameters(flat)
        xyz, knees, span, feet = points(values)
        projected = screen(xyz)
        err = projected-target
        body_err = err[:,1:5].mean(1)
        shoulder_tilt = ((projected[:,1]-projected[:,2])*shoulder_normal).sum(1)
        feet_delta = feet-ankle
        shoe_image = screen(shoe+feet_delta[:,:,None])
        shoe_error = shoe_image-shoe_obs
        witnessed_shoe = shoe_error*shoe_weight[...,None]
        priors = np.array([.11,.10,.20,.15,.60,.60,.050,.14,.050,.14])
        per = np.column_stack(((err*weight[...,None]/np.array([1.8,3,3,4,4,2.2,2.2,6,6])[None,:,None]).reshape(count,-1),
                               values/priors,np.maximum(span-leg_length+.00015,0)/.00015,
                               shoulder_tilt*shoulder_weight/.55,
                               (witnessed_shoe/3.4).reshape(count,-1)))
        velocity = np.diff(values,axis=0)*frame_rate / np.array([.024,.024,.024,.05,.23,.23,.027,.066,.027,.066])
        pinned_body = 0. if refit_body else 1.
        visible_body_shift = (xyz[:,:5]-np.concatenate((upper[:,:3],hip),axis=1))
        visible_body_shift[:,0]-=nose_offset
        body_prior = screen(xyz[:,:5])-screen(xyz[:,:5]-visible_body_shift)
        per = np.column_stack((per,(body_prior*pinned_body/1.25).reshape(count,10)))
        knee_screen_acceleration = np.diff(err[:,5:7],n=2,axis=0)*knee_weight[...,None]
        # The image strongly constrains X/Y, but a pose detector provides weak
        # evidence for depth. Join the swing and contact anchors in 3D and use
        # the observed acceleration on visible knees to retain fast steps.
        ankle_acceleration = np.diff(feet@ground_axes.T,n=2,axis=0)*free_transition[...,None]
        shoe_screen_acceleration = np.diff(shoe_error,n=2,axis=0)*shoe_temporal_weight[...,None]
        knee_depth_acceleration = np.diff(knees@forward,n=2,axis=0)
        accel = np.column_stack((np.diff(values[:,:6],n=2,axis=0)/np.array([.013,.013,.009,.035,.18,.18]),
                                 np.diff(body_err,n=2,axis=0)*temporal_weight[:,None]/.45,
                                 np.diff(pos[:,1,2]+values[:,2]-native_hip[:,2],n=2)[:,None]/.016,
                                 knee_screen_acceleration.reshape(count-2,4)/2.5,
                                 knee_depth_acceleration/.026,
                                 (ankle_acceleration/[.029,.014]).reshape(count-2,4),
                                 (shoe_screen_acceleration/2.5).reshape(count-2,12),
                                 (np.diff(flexion(span,lengths),n=2,axis=0)-bend_target/frame_rate**2)*bend_weight/.11,
                                 np.diff(body_prior.mean(1),n=2,axis=0)*pinned_body/.085))
        accel *= frame_rate**2
        if not pattern:
            return np.r_[per.ravel(),velocity.ravel(),accel.ravel()]
        mask = lil_matrix((per.size+velocity.size+accel.size, count*width),dtype=np.int8)
        row=0
        for arr,span in ((per,1),(velocity,2),(accel,3)):
            for i in range(len(arr)):
                mask[row:row+arr.shape[1],width*i:width*(i+span)] = 1
                row+=arr.shape[1]
        return mask.tocsr()
    zero=np.zeros(count*width)
    bound=np.tile(np.array([.18,.18,.30,.24,1.05,1.05,.12,.22,.12,.22])[body_columns:],count)
    result=least_squares(residual,zero,jac_sparsity=residual(zero,True),bounds=(-bound,bound),
                         max_nfev=65,ftol=.00015,xtol=.00008)
    values=parameters(result.x)
    _,_,_,feet = points(values)
    # A submillimetre projection closes numerical reach tolerances. A larger
    # change would reintroduce an unobserved body correction after the solve.
    for _ in range(5):
        delta=feet-hip-values[:,None,:3]
        excess=np.linalg.norm(delta,axis=2)-leg_length+.00002
        if excess.max()>.001:
            return {'applied':False,'reason':'unreachable_feet'}
        side=excess.argmax(1)
        values[:,:3]+=unit(delta[np.arange(count),side])*excess.max(1).clip(min=0)[:,None]
    _,mid,span,feet=points(values)
    if (span>leg_length).any():
        return {'applied':False,'reason':'unreachable_feet'}
    q,t=apply_reach(params,native,world,dict(shift=values[:,:3],knee=mid,ankle=feet,
                                            rotvec=ray*values[:,3,None]))
    for i in range(count):
        set_world(q[i],world_fk(q[i],t[i],native),7,world[i,7,:3,:3],native)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    vertices,joints,fitted=surface(decoder(ENGINE,params,native),q,t)
    clearance=[]
    patch_drift=[]
    peak_drift=[]
    for side,label in enumerate(('left','right')):
        ids = support['sole_'+label]
        heights=[(v[:,ids]@up).min(1) for v in (shape['vertices_camera'],vertices)]
        clearance.append(np.max(np.abs(heights[1]-heights[0])))
        patch = (sole[side]@up < heights[0][:,None]+.009) & fixed[:,side,None]
        displacement = np.linalg.norm(vertices[:,ids]-sole[side],axis=2)
        peak_drift.append(displacement[patch].max(initial=0.))
        # The whole supporting patch should stay fixed per frame. An isolated
        # skin vertex may have some shin weighting even with a fixed ankle.
        area_drift = np.sum(displacement*patch,axis=1)/np.maximum(patch.sum(axis=1),1)
        patch_drift.append(area_drift.max())
    def measure(matrix):
        body=matrix[..., :3,3]
        xyz=body[:,[7,13,41,68,73,69,74,15,43]].copy()
        xyz[:,0]+=matrix[:,7,:3,:3]@native['face_local'][0]
        err=screen(xyz)-target
        trusted=weight[:,:7]>.65
        torso=err[:,1:5,1].mean(1)
        accel=np.diff(torso,n=2)[temporal_weight>.5]
        return float(np.mean(np.linalg.norm(err[:,:7],axis=2)[trusted])),float(np.sqrt(np.mean(accel**2))) if len(accel) else None
    before,after=measure(world),measure(fitted)

    def leg_depth_peak(matrix):
        leg = matrix[..., :3, 3][:,leg_ids]@forward
        return float(np.abs(np.diff(leg,n=2,axis=0)).max()*1000)

    old_shoe_error = np.linalg.norm(screen(shoe)-shoe_obs,axis=3)
    new_shoe_error = np.linalg.norm(screen(shoe+(feet-ankle)[:,:,None])-shoe_obs,axis=3)
    shoe_error = [float(a[trusted_shoe].mean()) for a in (old_shoe_error,new_shoe_error)]
    depth_peak = [leg_depth_peak(w) for w in (world,fitted)]
    bend_peak = []
    for mats in (world,fitted):
        # Transform positions include a synthetic root. Keep the decoded
        # joint array untouched for subsequent partial-frame updates.
        xyz = mats[..., :3,3]
        span = np.linalg.norm(xyz[:,[70,75]]-xyz[:,[68,73]],axis=2)
        bend_peak.append(float(np.degrees(np.abs(np.diff(flexion(span,lengths),n=2,axis=0))).max()))
    report=dict(body_landmark_px=[before[0],after[0]],vertical_acceleration_error=[before[1],after[1]],
                max_sole_height_change_mm=1000*float(max(clearance)),
                planted_patch_displacement_mm=1000*float(max(patch_drift)),
                max_planted_vertex_displacement_mm=1000*float(max(peak_drift)),
                peak_leg_depth_acceleration_mm=depth_peak, shoe_landmark_px=shoe_error,
                peak_knee_bend_change_deg=bend_peak)
    if (max(clearance)>.003 or max(patch_drift)>.002 or max(peak_drift)>.006
            or shoe_error[1]>shoe_error[0]+.5 or depth_peak[1]>depth_peak[0]*1.03
            or (not refit_body and depth_peak[1]>.92*depth_peak[0])
            or (pop.any() and bend_peak[1]>bend_peak[0])
            or after[0]>before[0]
            or (before[1] is not None and after[1]>before[1]+.10)):
        return dict(applied=False,**report)
    params.update(poses=q,translation=t,body_motion_verified=np.asarray(True))
    shape.update(vertices_camera=vertices,joints_camera=joints)
    motion['transforms']=fitted
    save_result(folder,params,shape,motion)
    for key in ('targets','targets_final'):
        if key in support and support[key].shape==feet.shape:
            support[key] = support[key]+feet-ankle
    pending = folder/'support.body_motion.pending.npz'
    np.savez_compressed(pending, **support)
    pending.replace(folder/'support.npz')
    return dict(applied=True,**report)


if __name__=='__main__':
    folder,evidence=map(Path,sys.argv[1:])
    (folder/'supported_body_motion_report.json').write_text(json.dumps(fit(folder,evidence),indent=2))
