"""Continue a measured flat hand hold through its fingertip release."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from pipeline.refine_open_palm_support import (
    constrain_wrist_to_reach, lower_shoulder_for_contact, place_wrist,
)
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.contact import between, two_bone
from reference_pose.grip import set_world, world_fk


def release_frames(xy, scores, side, end, fps):
    wrist = xy[:,9+side]
    digits = (91,112)[side]+np.array([8,12,16])
    tips = xy[:,digits]
    settled = slice(max(0,end-3),end)
    start = np.median(tips[settled],axis=0)
    origin = np.median(wrist[settled],axis=0)
    length = np.median(np.linalg.norm(start-origin,axis=-1))
    if length < 13 or np.median(np.linalg.norm(tips[settled]-start,axis=-1)) > .13*length:
        return []
    release = []
    for index in range(end,min(len(wrist),end+max(2,round(.13*fps)))):
        lift = origin[1]-wrist[index,1]
        displacement = np.linalg.norm(tips[index]-start,axis=-1)
        reliable = (scores[index,digits]>3.5) & (displacement < max(3.,.14*length))
        if np.count_nonzero(reliable)<2 or scores[index,9+side]<3.7:
            break
        if lift < max(1.8,.06*length):
            if not release:
                continue
            break
        release.append((index,float(np.clip(lift/length,.08,.78))))
    return release


def refine(body):
    meta = read(body/'manifest.json')
    contacts = read(body/'palm_support_report.json')['applied']
    holds = [item for item in contacts if item.get('keep_wrist_orientation')]
    if not holds:
        return {'applied': []}
    observations = read(body/'observations.json')
    xy = np.asarray([row['xy'] for row in observations])
    scores = np.asarray([row['scores'] for row in observations])
    sequences = [(hold, release_frames(xy,scores,int(hold['side']=='right'),hold['end']+1,meta['fps']))
                 for hold in holds]
    if not any(release for _,release in sequences):
        return {'applied': []}
    params = archive(body/'final_parameters.npz')
    native = archive(body/'native_cache.npz')
    geometry = archive(body/'solved/geometry.npz')
    motion = archive(body/'solved/transforms.npz')
    support = archive(body/'support.npz')
    normal, floor = support['ground_normal'],float(support['ground_offset'])
    mesh, world = geometry['vertices_camera'],motion['transforms']
    names = read(body/'joint_names.json')
    skin_names = read(body/'skin_joint_names.json')
    skin = archive(body/'skinning.npz')['weights']
    focal, center = meta['focal_px'], np.asarray(meta['image_size'])/2
    def project(a):
        return a[...,:2]*focal/a[...,2:]+center

    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder,save_result,surface
    runtime = decoder(ENGINE,params,native)
    poses = params['poses'].copy()
    applied, rejected = [], []
    torso = torso_faces(np.asarray(read(body/'topology.json')),skin,skin_names)
    for hold, release in sequences:
        if not release:
            continue
        side = int(hold['side']=='right')
        label = hold['side'].capitalize()
        chain = ARM_CHAINS[side]
        wrist = chain[-1]
        clavicle = names.index(label+'Shoulder')
        tip_columns = [skin_names.index(label+'Hand'+digit+suffix)
                       for digit in ('Index','Middle','Ring') for suffix in ('3','4','End')]
        tip_region = np.flatnonzero(skin[:,tip_columns].sum(1)>.78)
        digit_regions = [(tuple(names.index(label+'Hand'+digit+suffix) for suffix in ('1','2','End')),
                          np.flatnonzero(skin[:,tip_columns[k:k+3]].sum(1)>.78))
                         for k,digit in zip((0,3,6),('Index','Middle','Ring'))]
        hand_region = np.flatnonzero(skin[:,[i for i,n in enumerate(skin_names)
                                             if n.startswith(label+'Hand')]].sum(1)>.78)
        palm = np.flatnonzero(skin[:,skin_names.index(label+'Hand')]>.80)
        if min(len(tip_region),len(hand_region),len(palm)) < 3:
            continue
        flat_index = hold['end']
        flat_points = mesh[flat_index,tip_region]
        low = np.argsort(flat_points@normal)[:max(3,len(tip_region)//6)]
        pivot = flat_points[low].mean(0)
        pivot = pivot+normal*(floor+.002-pivot@normal)
        flat_rotation = world[flat_index,wrist,:3,:3]
        flat_wrist = world[flat_index,wrist,:3,3]
        tip_local = (pivot-flat_wrist)@flat_rotation
        tangent = pivot-flat_wrist
        tangent -= normal*(tangent@normal)
        tangent /= np.linalg.norm(tangent)
        finger_bones = [i-1 for i,n in enumerate(names) if n.startswith(label+'Hand') and i!=wrist]
        selected, trials, measured = [], [], []
        first_release, last_release = release[0][0], release[-1][0]
        before_release = world[first_release-1]
        angular_limit = angular_steps(world[first_release-1:last_release+4], chain).max()+10.
        for index, slope in release:
            t = params['translation'][index]
            best = None
            direction = -tangent if project(pivot+tangent*.01)[0]>project(pivot)[0] else tangent
            for factor in np.unique(np.minimum(.87,slope+np.array([0.,.10,.20,.31]))):
                q = poses[index].copy()
                q[finger_bones] = poses[flat_index,finger_bones]
                bent = tangent*np.sqrt(1.-factor**2)-normal*factor
                rotation = between(tangent,bent)@flat_rotation
                goal = pivot-rotation@tip_local
                wrist_x_error = project(goal)[0]-xy[index,9+side,0]
                px_per_metre = abs(project(pivot+direction*.01)[0]-project(pivot)[0])*100
                goal += direction*np.clip(wrist_x_error/max(1.,px_per_metre),-.02,.02)
                now = world_fk(q,t,native)
                if np.linalg.norm(project(goal)-xy[index,9+side]) > 24.:
                    continue
                lower_shoulder_for_contact(q,now,clavicle,chain,goal,normal,native)
                now = world_fk(q,t,native)
                goal = constrain_wrist_to_reach(now[list(chain),:3,3],goal,normal)
                now[wrist,:3,:3] = rotation
                place_wrist(q,t,native,now,chain,goal)
                vertices,_,fit = surface(runtime,q[None],t[None])
                height = vertices[0]@normal-floor
                if height[hand_region].min()<.0005:
                    goal += normal*(.0005-height[hand_region].min())
                    place_wrist(q,t,native,fit[0],chain,goal)
                    vertices,_,fit = surface(runtime,q[None],t[None])
                    height = vertices[0]@normal-floor
                if height[tip_region].min()>.005:
                    for digit,region in digit_regions:
                        if not len(region):
                            continue
                        drop = float(np.clip(height[region].min()-.002,0.,.04))
                        if drop < .001:
                            continue
                        actual = world_fk(q,t,native)
                        points = actual[list(digit),:3,3]
                        target = constrain_wrist_to_reach(points,points[-1]-normal*drop,normal)
                        upper, lower, *_ = two_bone(*points,target,actual[digit[0],:3,:3],
                                                    actual[digit[1],:3,:3],pole_hint=normal)
                        set_world(q,actual,digit[0],upper,native)
                        set_world(q,world_fk(q,t,native),digit[1],lower,native)
                    vertices,_,fit = surface(runtime,q[None],t[None])
                    height = vertices[0]@normal-floor
                heel = float(np.quantile(height[palm],.15))
                tip = float(height[tip_region].min())
                actual = project(fit[0,wrist,:3,3])
                if angular_steps(np.array([before_release, fit[0]]), chain).max() > angular_limit:
                    continue
                score = (1000*abs(tip-.002)+np.linalg.norm(actual-xy[index,9+side]) + 8*abs(factor-slope)
                         + 2000*max(0.,-height[hand_region].min()))
                if best is None or score < best[0]:
                    best = score,q,vertices,fit,height,heel,tip,actual
            if best is None:
                break
            _,q,vertices,fit,height,heel,tip,actual = best
            before = float((mesh[index,tip_region]@normal-floor).min())
            err = float(np.linalg.norm(actual-xy[index,9+side]))
            if (not -.001<=tip<=.008 or heel<.008 or height[hand_region].min()<-.001
                    or err>15. or np.any(forearm_inside_torso(fit,vertices,torso,focal)
                                         & ~forearm_inside_torso(world[index:index+1],mesh[index:index+1],torso,focal))):
                rejected.append(dict(side=hold['side'],frame=int(params['source_frames'][index]),
                                     tip_gap_mm=1000*tip,palm_gap_mm=1000*heel,wrist_error_px=err))
                break
            selected.append(index)
            trials.append(q)
            before_release = fit[0]
            measured.append(dict(frame=int(params['source_frames'][index]),tip_gap_mm=[before*1000,tip*1000],
                                 palm_gap_mm=heel*1000,wrist_error_px=err))
        if not selected:
            continue
        end_contact = selected[-1]
        original_pose = poses[end_contact]
        delta = Rotation.from_matrix(trials[-1]@original_pose.swapaxes(-1,-2)).as_rotvec()
        altered = np.linalg.norm(delta,axis=-1)>1.e-5
        for step,weight in enumerate((.50,.15),1):
            index = end_contact+step
            if index>=len(poses):
                break
            airborne = poses[index].copy()
            airborne[altered] = Rotation.from_rotvec(delta[altered]*weight).as_matrix()@airborne[altered]
            t = params['translation'][index]
            now = world_fk(airborne,t,native)
            wrist_goal = constrain_wrist_to_reach(now[list(chain),:3,3],world[index,wrist,:3,3],normal)
            place_wrist(airborne,t,native,now,chain,wrist_goal)
            preview,_,fit = surface(runtime,airborne[None],t[None])
            height = preview[0]@normal-floor
            lift = max(.008-height[tip_region].min(),.002-height[hand_region].min(),0.)
            if 0.<lift<.026:
                place_wrist(airborne,t,native,fit[0],chain,wrist_goal+normal*lift)
                preview,_,fit = surface(runtime,airborne[None],t[None])
                height = preview[0]@normal-floor
            if height[tip_region].min()<.007 or height[hand_region].min()<.001:
                break
            selected.append(index)
            trials.append(airborne)
        vertices, joints, fitted = surface(runtime,np.asarray(trials),params['translation'][selected])
        sole_ids = np.union1d(support['sole_left'],support['sole_right'])
        shift = np.linalg.norm(vertices[:,sole_ids]-mesh[selected][:,sole_ids],axis=-1).max()
        lo,hi = selected[0]-1,min(len(world),selected[-1]+2)
        composite = world[lo:hi].copy()
        composite[np.asarray(selected)-lo]=fitted
        candidate_steps = angular_steps(composite,chain)
        angle = candidate_steps.max()-angular_steps(world[lo:hi],chain).max()
        crossing = forearm_inside_torso(fitted,vertices,torso,focal) & ~forearm_inside_torso(
            world[selected],mesh[selected],torso,focal)
        if shift>.0001 or angle>10. or crossing.any():
            peak_frame = int(params['source_frames'][lo+np.argmax(candidate_steps)//3+1])
            rejected.append(dict(side=hold['side'],reason='continuity',added_angle_deg=float(angle),
                                 peak_frame=peak_frame,checked_contact=measured))
            continue
        poses[selected] = trials
        geometry['vertices_camera'][selected] = vertices
        geometry['joints_camera'][selected] = joints
        motion['transforms'][selected] = fitted
        applied.append(dict(side=hold['side'],start=int(selected[0]),end=int(end_contact),
                            frames=measured,sole_shift_mm=float(shift*1000)))
    if applied:
        params['poses'] = poses
        save_result(body,params,geometry,motion)
    return dict(applied=applied,rejected=rejected)


if __name__ == '__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report = refine(body)
    (body/'fingertip_release_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
