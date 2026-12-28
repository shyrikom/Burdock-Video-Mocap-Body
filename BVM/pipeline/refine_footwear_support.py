"""Keep heel pitch on a shoe while the forefoot contacts the calibrated floor."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_jump_feet import axis_landmarks
from pipeline.refine_limb_depth import archive, read
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from reference_pose.apply_reach import apply_reach
from reference_pose.automatic_support import runs
from reference_pose.grip import set_world, world_fk
from reference_pose.image_support import fit_root
from reference_pose.limb_depth import project
from reference_pose.resting_body import unit


def outsole_edge(gray, point, size):
    """Trace the local lower edge of a shoe near a reliable pose landmark."""
    x,y=np.round(point).astype(int)
    width=max(2,round(.10*size))
    below=max(8,round(.54*size))
    if y<6 or y+below>=len(gray) or x-width<0 or x+width>=gray.shape[1]:
        return np.nan
    line=np.median(gray[y-5:y+below,x-width:x+width+1],axis=1).astype(float)
    contrast=np.abs(line[5:]-line[:-5])
    i=int(np.argmax(contrast))
    if contrast[i]<28 or i==len(contrast)-1:
        return np.nan
    return float(i-3)


def sole_offsets(source, frames, image, visible):
    cap=cv2.VideoCapture(source)
    offsets=np.full(image.shape[:-1],np.nan)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]))
    try:
        for i in range(len(frames)):
            ok,pixels=cap.read()
            if not ok:
                break
            gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
            for side in range(2):
                pair=image[i,side]
                size=np.linalg.norm(pair[1]-pair[0])
                if size<14 or not visible[i,side].all():
                    continue
                for end,point in enumerate(pair):
                    offsets[i,side,end]=outsole_edge(gray,point,size)
    finally:
        cap.release()
    return offsets


def refine(folder,evidence):
    report_path=folder/'scene_gravity_report.json'
    camera_path=folder/'camera_motion_report.json'
    if (not report_path.is_file() or not read(report_path).get('accepted')
            or not camera_path.is_file() or read(camera_path).get('status')!='stationary'
            or any((folder/f'{name}_camera.npz').is_file() for name in ('floor','pan'))):
        return {'applied':[]}
    params=archive(folder/'final_parameters.npz')
    if params.get('shoe_support_adjusted'):
        previous=folder/'footwear_support_report.json'
        return read(previous) if previous.is_file() else {'applied':[]}
    track=archive(evidence)
    frames=params['source_frames']
    if (len(frames)<10 or not np.array_equal(frames,track['source_frames'])
            or not np.all(np.diff(frames)==1)):
        return {'applied':[]}
    support=archive(folder/'support.npz')
    state=support['state']
    meta=read(folder/'manifest.json')
    fps=meta['fps']
    rows=read(folder/'observations.json')
    alternate=np.asarray([row['xy'] for row in rows])[:,[[19,17],[22,20]]]
    landmarks=track['xyc'][:,[[17,15],[20,18]]]
    width=meta['image_size'][0]/640.
    image=landmarks[...,:2]
    reliable=(landmarks[...,2]>.75)&(np.linalg.norm(image-alternate,axis=3)<5.5*width)
    ground=state>0
    if np.sum(ground.all(1)) < max(8,round(fps*.35)):
        return {'applied':[]}
    offsets=sole_offsets(meta['source'],frames,image,reliable)
    floor=float(support['ground_offset'])
    up=support['ground_normal']
    center=np.asarray(meta['image_size'])/2
    focal=meta['focal_px']
    baseline=archive(folder/'solved/transforms.npz')
    mesh=archive(folder/'solved/geometry.npz')
    native=archive(folder/'native_cache.npz')
    world=baseline['transforms']
    pos=world[..., :3,3].astype(float)
    ankle=pos[:,[70,75]]
    ball=pos[:,[71,76]]
    axes=unit(np.cross(up,ball-ankle))
    sole_ids=[support['sole_'+label] for label in ('left','right')]
    clouds=[mesh['vertices_camera'][:,ids].astype(float) for ids in sole_ids]
    marks=np.stack([axis_landmarks(ankle[:,s],ball[:,s],cloud) for s,cloud in enumerate(clouds)],axis=1)
    old_image=project(marks,focal,center)
    angles=np.zeros_like(state,dtype=float)
    yaw=np.zeros_like(angles)
    anchor_delta=np.zeros_like(ankle)
    depth=unit(np.array([0.,0.,1.])-up[2]*up)
    ground_axes=np.stack((unit(np.cross(up,depth)),depth))
    profiles=[]
    candidates=[]
    minimum=max(9,round(.39*fps))
    for side in (0,1):
        for lo,hi in runs(ground[:,side]):
            if hi-lo<minimum:
                continue
            ids=np.arange(lo,hi)
            good = ids[reliable[ids,side].all(1)]
            if len(good)<minimum:
                continue
            # A persistent rear-to-front sole offset is evidence of a raised
            # heel. Temporary toe-off and apparently airborne shoes are
            # handled by the existing release solver.
            shoe_depth=offsets[good,side,0]-offsets[good,side,1]
            observed_depth=shoe_depth[np.isfinite(shoe_depth)]
            candidate=dict(side=side,first=int(lo),last=int(hi-1),visible_edges=len(observed_depth))
            candidates.append(candidate)
            if len(observed_depth)<max(5,round(len(good)*.33)):
                continue
            padding=float(np.median(observed_depth))
            candidate['relative_edge_px']=padding
            if (padding < 2.8*width or padding>21*width
                    or np.median(abs(observed_depth-padding))>3.1*width):
                continue
            xy=.75*image[good,side]+.25*alternate[good,side]
            delta=(xy[:,1]-xy[:,0])/1.12
            pivot=ball[good,side]
            def difference(values):
                pitch,heading=values
                turn=Rotation.from_rotvec(pitch*axes[good,side]+heading*up).as_matrix()
                pts=(marks[good,side]-pivot[:,None])@turn.transpose(0,2,1)+pivot[:,None]
                screen=project(pts,focal,center)
                return ((screen[:,1]-screen[:,0])-delta)/width
            def residual(values):
                return np.r_[difference(values).ravel(),values*np.sqrt(len(good))*2.]
            result=least_squares(residual,[.10,0.],bounds=([0.,-.38],[.50,.38]),loss='soft_l1',f_scale=3.)
            angle,heading=result.x
            old_fit,new_fit=[float(np.median(np.linalg.norm(difference(x),axis=1))) for x in ([0.,0.],result.x)]
            candidate.update(pitch_deg=float(np.degrees(angle)),yaw_deg=float(np.degrees(heading)),fit_error_px=[old_fit,new_fit])
            if angle<.075 or new_fit>.87*old_fit:
                continue
            weight=np.ones(len(ids))
            fade=max(2,round(.12*fps))
            if lo>0: weight=np.minimum(weight,(ids-lo+1)/fade)
            if hi<len(frames): weight=np.minimum(weight,(hi-ids)/fade)
            angles[ids,side]=angle*weight
            yaw[ids,side]=heading*weight
            turn=Rotation.from_rotvec(angle*axes[good,side]+heading*up).as_matrix()
            rotated=(marks[good,side]-pivot[:,None])@turn.transpose(0,2,1)+pivot[:,None]
            soles=rotated+(floor-rotated@up)[...,None]*up
            edge_valid=np.isfinite(offsets[good,side])
            edge=image[good,side].copy()
            edge[...,1]+=np.nan_to_num(offsets[good,side])
            # Align the support point in the floor plane once per interval.
            # A single world offset prevents shoe landmark noise from making
            # the reoriented foot slide while it bears weight.
            def anchor_error(delta):
                shift=delta@ground_axes
                pose=project(rotated+shift,focal,center)
                footprint=project(soles+shift,focal,center)
                return np.r_[((pose-xy)*np.array([.75,1.25])[None,:,None]/(2.5*width)).ravel(),
                             ((footprint-edge)[edge_valid]/(4.5*width)).ravel(),
                             delta*np.sqrt(len(good))/np.array([.04,.085])]
            correction=least_squares(anchor_error,np.zeros(2),bounds=([-.045,-.055],[.045,.055]),
                                     loss='soft_l1',f_scale=3.)
            anchor_delta[ids,side]=weight[:,None]*(correction.x@ground_axes)
            profiles.append(dict(side=('left','right')[side],frames=[int(frames[lo]),int(frames[hi-1])],
                                 pitch_deg=float(np.degrees(angle)),measured_relative_edge_px=padding,
                                 shoe_axis_error_px=[old_fit,new_fit]))
    if not profiles:
        return {'applied':[],'reason':'no_consistent_raised_heel','candidates':candidates}
    turns=Rotation.from_rotvec((axes*angles[...,None]+up*yaw[...,None]).reshape(-1,3)).as_matrix().reshape(len(frames),2,3,3)
    feet=ball+(turns@(ankle-ball)[...,None])[...,0]+anchor_delta
    # The ball remains the local pivot. The toe orientation keeps the original
    # contact patch while the virtual shoe heel bridges the inferred gap.
    for side,cloud in enumerate(clouds):
        toe_mask=np.isin(sole_ids[side],support['toe_'+('left','right')[side]])
        turned=(cloud-ball[:,side,None])@turns[:,side].transpose(0,2,1)+ball[:,side,None]
        turned[:,toe_mask]=cloud[:,toe_mask]
        gap=(turned@up-floor).min(1)
        active=angles[:,side]>0
        feet[:,side]+=np.maximum(.003-gap,0.)[:,None]*up*active[:,None]
    material_move=np.linalg.norm(feet-ankle,axis=2)
    if material_move.max()>.10:
        return {'applied':[],'reason':'excessive_foot_shift',
                'max_foot_shift_mm':float(1000*material_move.max()),'profiles':profiles}
    reference=dict(native,translation=params['translation'])
    try:
        move,_=fit_root(world,feet,np.ones_like(state,dtype=bool),reference,meta)
    except ValueError:
        return {'applied':[],'reason':'footwear_targets_unreachable'}
    if np.linalg.norm(move,axis=1).max()>.045:
        return {'applied':[],'reason':'torso_reach_regression'}
    hip,knee=(pos[:,ids] for ids in ([68,73],[69,74]))
    lengths=np.stack((np.linalg.norm(knee-hip,axis=2),np.linalg.norm(ankle-knee,axis=2)),axis=2)
    start=hip+move[:,None]
    mid,span=knees_for_fixed_feet(start.reshape(-1,3),(knee+move[:,None]).reshape(-1,3),
                                 feet.reshape(-1,3),lengths.reshape(-1,2))
    if np.any(span>=lengths.sum(2).ravel()):
        return {'applied':[],'reason':'footwear_targets_unreachable'}
    poses,locations=apply_reach(params,native,world,dict(shift=move,ankle=feet,knee=mid.reshape(-1,2,3)))
    for i,side in np.argwhere(angles>0):
        foot=70+5*side
        set_world(poses[i],world_fk(poses[i],locations[i],native),foot,turns[i,side]@world[i,foot,:3,:3],native)
        set_world(poses[i],world_fk(poses[i],locations[i],native),foot+1,world[i,foot+1,:3,:3],native)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    vertices,joints,fitted=surface(decoder(ENGINE,params,native),poses,locations)
    revised=[]
    for side,ids in enumerate(sole_ids):
        cloud=vertices[:,ids]
        toe_indices=support['toe_'+('left','right')[side]]
        gap=(cloud@up-floor).min(1)
        toe_gap=(vertices[:,toe_indices]@up-floor).min(1)
        old_gap=(clouds[side]@up-floor).min(1)
        if gap.min() < min(-.004,old_gap.min()-.002):
            return {'applied':[],'reason':'sole_penetration'}
        active=angles[:,side]>0
        if active.any() and np.quantile(toe_gap[active],.90)>.019:
            return {'applied':[],'reason':'forefoot_lost_contact'}
        revised.append(axis_landmarks(fitted[:,70+5*side,:3,3],fitted[:,71+5*side,:3,3],cloud))
    new_image=project(np.stack(revised,axis=1),focal,center)
    used=reliable&(angles[...,None]>0)
    old_error=float(np.linalg.norm(old_image-image,axis=3)[used].mean()/width)
    new_error=float(np.linalg.norm(new_image-image,axis=3)[used].mean()/width)
    report=dict(shoe_end_error_px=[old_error,new_error])
    if new_error>old_error*1.04:
        return dict(applied=[],reason='shoe_projection_regression',profiles=profiles,**report)
    for profile in profiles:
        side=('left','right').index(profile['side'])
        first,last=profile['frames']
        take=(frames>=first)&(frames<=last)
        patch=vertices[:,sole_ids[side]]
        forward=unit(fitted[:,71+5*side,:3,3]-fitted[:,70+5*side,:3,3])
        along=((patch-feet[:,side,None])*forward[:,None]).sum(2)
        rear=along<=np.quantile(along,.18,axis=1)[:,None]
        heel=np.where(rear,patch@up-floor,np.inf).min(1)
        profile['bare_mesh_heel_clearance_mm']=float(np.median(heel[take])*1000)
    params.update(poses=poses,translation=locations,shoe_support_adjusted=np.asarray(True))
    mesh.update(vertices_camera=vertices,joints_camera=joints)
    baseline['transforms']=fitted
    support.update(foot_rot=fitted[:,[70,75],:3,:3],toe_rot=fitted[:,[71,76],:3,:3],
                   targets=feet,targets_final=feet)
    save_result(folder,params,mesh,baseline)
    pending=folder/'support.footwear.pending.npz'
    np.savez_compressed(pending,**support)
    pending.replace(folder/'support.npz')
    return dict(applied=profiles,**report)


if __name__=='__main__':
    folder,evidence=map(Path,sys.argv[1:])
    (folder/'footwear_support_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf-8')
