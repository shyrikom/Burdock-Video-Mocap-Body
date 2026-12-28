"""Retain a corroborated kneeling support without shifting the foot or pelvis."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_reach import from_shoulder
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.knee_floor import LEG_CHAINS, angle_path, intervals, knee_at_ankle, pelvis_path, surface_patch
from reference_pose.resting_body import project


def anchored_chains(initial, translation, world, native, normal, chain, angles, shift):
    """Recompute both leg chains and keep the hand goals if the pelvis moves."""
    candidate = initial.copy()
    translation = translation+shift
    for i, (pose, offset, original, drop) in enumerate(zip(candidate,translation,world,shift)):
        if not np.any(drop) and not np.any(angles[i]):
            continue
        for limb in (*LEG_CHAINS,*ARM_CHAINS):
            first, middle, end = limb
            points = original[:, :3, 3][list(limb)]
            root, joint, endpoint = points
            adjusted_root = root+drop
            if limb in LEG_CHAINS:
                if angles.ndim==2:
                    turn = angles[i, int(limb!=chain)]
                else:
                    turn = angles[i] if limb==chain else 0.
                new_joint,reached = knee_at_ankle(points,adjusted_root,turn,normal)
            else:
                new_joint, reached = from_shoulder(root,joint,endpoint,adjusted_root,normal)
            rotations = (between(joint-root,new_joint-adjusted_root), between(endpoint-joint,reached-new_joint))
            for node, correction in zip((first,middle),rotations):
                set_world(pose,world_fk(pose,offset,native),node,correction@original[node,:3,:3],native)
            set_world(pose,world_fk(pose,offset,native),end,original[end,:3,:3],native)
    return candidate, translation


def refine(body):
    manifest = read(body/'manifest.json')
    observations = read(body/'observations.json')
    params = archive(body/'final_parameters.npz')
    frames = params['source_frames']
    if not np.array_equal(frames, [row['frame'] for row in observations]):
        raise ValueError('Knee observations and evaluated pose use different source frames.')
    geometry = archive(body/'solved/geometry.npz')
    motion = archive(body/'solved/transforms.npz')
    native = archive(body/'native_cache.npz')
    support = archive(body/'support.npz')
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    focal, center, fps = manifest['focal_px'], np.asarray(manifest['image_size'])/2, manifest['fps']
    world, vertices = motion['transforms'], geometry['vertices_camera']
    skin = archive(body/'skinning.npz')['weights']
    skin_names = read(body/'skin_joint_names.json')
    xy = np.asarray([row['xy'] for row in observations])
    scores = np.asarray([row['scores'] for row in observations])
    poses, translations = params['poses'].copy(), params['translation'].copy()
    soles = np.union1d(support['sole_left'], support['sole_right'])
    applied, rejected = [], []
    edited = False
    runtime = None
    scene_report = body/'scene_gravity_report.json'
    foot_report = body/'support_report.json'
    braced = np.zeros((len(frames),2),bool)
    if (scene_report.is_file() and foot_report.is_file()
            and 'knee_based_height_change_mm' in read(scene_report)):
        for hold in read(foot_report).get('instep_contacts',[]):
            braced[hold['start']:hold['end']+1,hold['side']] = True
    on_mat = braced.all(1)
    sides = (np.argsort(-np.median(scores[on_mat,13:15],axis=0)) if on_mat.any()
             else range(2))
    for side in sides:
        label, chain = ('Left','Right')[side], LEG_CHAINS[side]
        location = world[:, :, :3, 3][:, chain]
        length = np.median(np.linalg.norm(np.diff(location, axis=1), axis=-1).sum(axis=1))
        ids = surface_patch(vertices, location[:, 1], skin, skin_names, label, length)
        if len(ids) < 12:
            continue
        patch = vertices[:, ids]
        pixel = xy[:,13+side]
        holds = intervals(location, patch, pixel, scores[:,13+side], normal, floor, focal, center, fps,on_mat)
        for lo, hi in holds:
            baseline = (patch[lo:hi]@normal-floor).min(axis=1)
            record = dict(side=label[0].lower(), start=int(frames[lo]), end=int(frames[hi-1]))
            if baseline.min() >= -.002 and baseline.max() <= .009:
                applied.append(dict(record, method='already_supported', max_gap_mm=float(baseline.max()*1000)))
                continue
            fade = max(2, round(.15*fps))
            a, b = max(0, lo-fade), min(len(frames), hi+fade)
            keys = np.arange(a,b)
            window = slice(a,b)
            hold = slice(lo-a,hi-a)
            axes, angles, pad, anchor = angle_path(location[window], patch[window], pixel[window], normal,
                                                   floor, focal, center, fps, lo-a, hi-a)
            if runtime is None:
                os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
                sys.path.insert(0,str(ENGINE))
                from reference_pose.native_surface import decoder, save_result, surface
                runtime = decoder(ENGINE, params, native)
            candidate = poses[window].copy()
            translation = translations[window]
            spins = Rotation.from_rotvec(axes*angles[:, None]).as_matrix()
            for i, (pose, offset, frame) in enumerate(zip(candidate, translation, keys)):
                for level, joint in enumerate(chain):
                    orientation = world[frame, joint, :3, :3]
                    if level < 2:
                        orientation = spins[i]@orientation
                    set_world(pose, world_fk(pose,offset,native), joint, orientation, native)
            before = (vertices[window]@normal-floor).min(axis=1)
            original_error = np.linalg.norm(project(location[window,1],focal,center)-pixel[window],axis=1)
            fixed = [chain[-1] for chain in LEG_CHAINS]

            def evaluate(candidate, translation, pad, anchor, other_ids=None):
                skinned, joints, fitted = surface(runtime,candidate,translation)
                contact = (skinned[hold][:,ids]@normal-floor).min(axis=1)
                penetration = (skinned@normal-floor).min(axis=1)
                old_feet = vertices[window][:,soles]
                new_feet = skinned[:,soles]
                near_floor = (old_feet@normal-floor) < .024
                surface_move = np.linalg.norm(new_feet-old_feet,axis=-1)
                sole_shift = float(surface_move[near_floor].max(initial=0.))
                kept_ankles = fitted[:,:,:3,3][:,fixed]-world[window,:,:3,3][:,fixed]
                image = project(fitted[:,chain[1],:3,3], focal, center)
                change = np.linalg.norm(image-pixel[window],axis=1)-original_error
                centerline = skinned[:,ids[pad]].mean(axis=1)[hold]-anchor
                horizontal = centerline-(centerline@normal)[:,None]*normal
                drift = np.linalg.norm(horizontal,axis=1)
                previous_pad = vertices[lo:hi][:,ids[pad]].mean(axis=1)-anchor
                previous_pad -= (previous_pad@normal)[:,None]*normal
                previous_drift = np.linalg.norm(previous_pad,axis=1).max()
                new_step = np.linalg.norm(np.diff(horizontal,axis=0),axis=1).max(initial=0.)
                previous_step = np.linalg.norm(np.diff(previous_pad,axis=0),axis=1).max(initial=0.)
                steps = angular_steps(fitted,chain).max()-angular_steps(world[window],chain).max()
                details = dict(gap_mm=[float(baseline.max()*1000),float(contact.max()*1000)],
                               max_penetration_mm=float(max(0., -contact.min())*1000),
                               sole_shift_mm=sole_shift*1000,
                               pad_drift_mm=[float(previous_drift*1000),float(drift.max()*1000)],
                               max_ankle_shift_mm=float(np.linalg.norm(kept_ankles,axis=-1).max()*1000),
                               added_knee_error_px=float(change[hold].max()),
                               added_angular_step_deg=float(steps))
                other_safe = True
                allowed_error = 6.
                if other_ids is not None:
                    other_height = (skinned[hold][:,other_ids]@normal-floor).min(1)
                    other_safe = other_height.min()>=-.004 and other_height.max()<=.014
                    allowed_error = .045*np.median(np.linalg.norm(
                        xy[window,5:7].mean(1)-xy[window,11:13].mean(1),axis=1)) + 8.
                    details['other_knee_gap_mm'] = float(other_height.max()*1000)
                    details['other_knee_penetration_mm'] = float(max(0.,-other_height.min())*1000)
                allowed_gap = .018 if other_ids is not None else .014
                acceptable = (contact.min() >= -.004 and contact.max() <= allowed_gap
                              and drift.max() <= max(.044, .78*previous_drift) and new_step <= previous_step+.005
                              and sole_shift <= .0035 and np.linalg.norm(kept_ankles,axis=-1).max() <= .00025
                              and not np.any(penetration < np.minimum(before, -.003)-.004)
                              and other_safe and change.max() < allowed_error and steps < 11.
                              and np.mean(abs(contact-.003)) < .75*np.mean(abs(baseline-.003)))
                return acceptable, details, skinned, joints, fitted

            acceptable, details, skinned, joints, fitted = evaluate(candidate,translation,pad,anchor)
            method = 'fixed_ankle_knee_arc'
            overlap = [item for item in applied if item['start'] <= frames[b-1] and item['end'] >= frames[a]]
            paired_knees = on_mat[lo:hi].all() and any(
                item['side']!=record['side'] and item['start']<=frames[lo] and item['end']>=frames[hi-1]
                for item in overlap)
            if not acceptable and (not overlap or paired_knees):
                other = LEG_CHAINS[1-side]
                legs = np.stack([world[window,:,:3,3][:,limb] for limb in (chain,other)],axis=1)
                columns = [i for i, name in enumerate(skin_names) if name.startswith(label+'Leg')]
                share = skin[ids][:,columns].sum(1)
                other_support = other_ids = None
                if paired_knees:
                    other_label = ('Right','Left')[side]
                    other_length = np.median(np.linalg.norm(np.diff(legs[:,1],axis=1),axis=-1).sum(1))
                    other_ids = surface_patch(vertices[window],legs[:,1,1],skin,skin_names,
                                              other_label,other_length)
                    if len(other_ids)<12:
                        rejected.append(dict(record, **details, reason='other_knee_surface_unavailable'))
                        continue
                    other_columns = [i for i,name in enumerate(skin_names) if name.startswith(other_label+'Leg')]
                    other_support = (vertices[window][:,other_ids],skin[other_ids][:,other_columns].sum(1),
                                     xy[window,14-side])
                shift, turns, pad, anchor = pelvis_path(legs,patch[window],share,pixel[window],normal,
                                                        floor,focal,center,lo-a,hi-a,fps,other_support)
                candidate, translation = anchored_chains(poses[window],translations[window],world[window],
                                                         native,normal,chain,turns,shift)
                acceptable, details, skinned, joints, fitted = evaluate(
                    candidate,translation,pad,anchor,other_ids)
                details['max_pelvis_shift_mm'] = float(np.linalg.norm(shift,axis=1).max()*1000)
                method = ('paired_knees_with_fixed_ankles' if paired_knees
                          else 'bounded_pelvis_with_fixed_ankles')
            if not acceptable:
                rejected.append(dict(record, **details, reason='surface_or_pose_guard'))
                continue
            poses[window] = candidate
            translations[window] = translation
            geometry['vertices_camera'][window], geometry['joints_camera'][window] = skinned, joints
            motion['transforms'][window] = fitted
            applied.append(dict(record, **details, method=method))
            edited = True
    if edited:
        params['poses'] = poses
        params['translation'] = translations
        save_result(body,params,geometry,motion)
    return dict(applied=applied,rejected=rejected)


if __name__ == '__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    result = refine(body)
    (body/'knee_floor_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
