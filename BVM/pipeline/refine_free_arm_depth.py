"""Refit a reaching arm between two palm contacts while the opposite arm bears weight."""

import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.contact import between
from reference_pose.free_arm_depth import solve_palm, solve_reach
from reference_pose.grip import set_world, world_fk
from reference_pose.resting_body import project, unit


def witnesses(folder, frames, xy, side, size):
    """Use a second estimate when it independently confirms the same limb."""
    points = xy[:,[7+side,9+side]].copy()
    path = folder/'knee_sapiens.npz'
    if not path.is_file():
        return points, 0
    data = archive(path)
    source = data['source_frames']
    location = np.searchsorted(frames,source)
    match = (location<len(frames)) & (frames[np.minimum(location,len(frames)-1)]==source)
    location = location[match]
    landmark = data['xyc'][match][:,[7+side,(62,41)[side]]]
    agrees = (np.linalg.norm(landmark[:,:,:2]-points[location],axis=2)<.064*size) & (landmark[:,:,2]>.64)
    points[location] += np.where(agrees[:,:,None],.5*(landmark[:,:,:2]-points[location]),0.)
    return points, int(np.count_nonzero(agrees.any(1)))


def wrist_transition(pixels, left, lo, hi, right, size, fps):
    """If a wrist already moves on the surface, place the solve boundary before that motion."""
    travel = max(3,round(.24*fps))
    start, stop = max(left,lo-travel),min(right,hi+travel)
    before = np.median(pixels[start:min(lo+1,start+3)],axis=0)
    after = np.median(pixels[max(hi,stop-2):stop+1],axis=0)
    if np.linalg.norm(pixels[lo]-before)>.030*size:
        lo = start
    if np.linalg.norm(pixels[hi]-after)>.030*size:
        hi = stop
    return lo, hi


def refine(folder):
    contact_file = folder/'palm_support_report.json'
    holds = read(contact_file).get('applied',[]) if contact_file.is_file() else []
    applied, rejected = [], []
    if len(holds)<3:
        return dict(applied=applied,rejected=rejected)

    params = archive(folder/'final_parameters.npz')
    motion = archive(folder/'solved/transforms.npz')
    geometry = archive(folder/'solved/geometry.npz')
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    observations = read(folder/'observations.json')
    manifest = read(folder/'manifest.json')
    frames = params['source_frames']
    if not np.array_equal(frames,[row['frame'] for row in observations]):
        return dict(applied=applied,rejected=rejected)
    xy = np.array([row['xy'] for row in observations])
    scores = np.array([row['scores'] for row in observations])
    world, mesh = motion['transforms'], geometry['vertices_camera']
    fps, focal, center = manifest['fps'],manifest['focal_px'],np.asarray(manifest['image_size'])/2
    n, floor = support['ground_normal'],float(support['ground_offset'])
    size = np.median(np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1),axis=1))
    if not np.isfinite(size) or size<40:
        return dict(applied=applied,rejected=rejected)
    horizontal = abs(unit(world[:,4,:3,3]-world[:,1,:3,3])@n)<.49
    skin = archive(folder/'skinning.npz')['weights']
    names = read(folder/'skin_joint_names.json')
    joints_by_name = {name:i for i,name in enumerate(read(folder/'joint_names.json'))}
    faces = torso_faces(np.asarray(read(folder/'topology.json')),skin,names)
    sole = np.union1d(support['sole_left'],support['sole_right'])
    runtime = None
    for side,chain in enumerate(ARM_CHAINS):
        label,other = ('Left','Right')[side],('Right','Left')[side]
        intervals = sorted((h['start'],h['end']) for h in holds if h['side']==label.lower())
        opposing = [(h['start'],h['end']) for h in holds if h['side']==other.lower()]
        if len(intervals)<2 or not opposing:
            continue
        pixels, corroborated = witnesses(folder,frames,xy,side,size)
        hand = np.flatnonzero(skin[:,[j for j,name in enumerate(names) if name.startswith(label+'Hand')]].sum(1)>.75)
        anchor_hand = np.flatnonzero(skin[:,[j for j,name in enumerate(names) if name.startswith(other+'Hand')]].sum(1)>.75)
        for (left,release),(landing,right) in zip(intervals,intervals[1:]):
            if landing-release < max(10,round(.40*fps)) or right>=len(frames):
                continue
            lo,hi = wrist_transition(pixels[:,1],left,release,landing,right,size,fps)
            if not any(start<=lo and end>=hi for start,end in opposing):
                continue
            keys = np.arange(lo,hi+1)
            if np.mean(horizontal[keys])<.94:
                continue
            landmarks = pixels[keys]
            wrist_range = np.linalg.norm(landmarks[:,1]-landmarks[0,1],axis=1)
            confidence = scores[keys][:,[7+side,9+side]]
            if wrist_range.max()<.33*size or np.mean(confidence.min(1)>3.4)<.70:
                continue
            baseline = world[keys]
            old_peak = float(angular_steps(baseline,chain).max())
            if old_peak<6.5*30./fps:
                continue
            points = baseline[:,chain][:,:,:3,3]
            raw = native['transforms'][keys][:,chain][:,:,:3,3]
            clearance = (mesh[keys][:,hand]@n-floor).min(1)
            pads = (keys<=release) | (keys>=landing)
            result = solve_reach(points,raw,landmarks,confidence,focal,center,size,fps,n,
                                 clearance+.001,pads)
            if result is None:
                continue
            directions,aim = result
            q = params['poses'][keys].copy()
            roots = params['translation'][keys]
            wrist_turn = baseline[:,chain[2],:3,:3]
            knuckle_names = [label+'Hand'+digit+'1' for digit in ('Index','Middle','Ring','Pinky')]
            if xy.shape[1]>=133 and all(name in joints_by_name for name in knuckle_names):
                joints = [joints_by_name[name] for name in knuckle_names]
                relative = (baseline[:,joints][:,:,:3,3]-points[:,2,None,:]) @ wrist_turn
                hand_pixels = (91,112)[side]+np.array([0,5,9,13,17])
                fixed = pads & (clearance<.015)
                fixed[[0,-1]] = True
                wrist_turn = solve_palm(wrist_turn,native['transforms'][keys,chain[2],:3,:3],
                                        aim[:,2],relative,xy[keys][:,hand_pixels],
                                        scores[keys][:,hand_pixels],fixed,focal,center,fps)
            for i in range(1,len(keys)-1):
                for j,node in enumerate(chain[:2]):
                    old = points[i,j+1]-points[i,j]
                    orientation = between(old,directions[i,j])@baseline[i,node,:3,:3]
                    set_world(q[i],world_fk(q[i],roots[i],native),node,orientation,native)
                set_world(q[i],world_fk(q[i],roots[i],native),chain[2],wrist_turn[i],native)
            if runtime is None:
                sys.path.insert(0,str(ENGINE))
                from reference_pose.native_surface import decoder, save_result, surface
                runtime = decoder(ENGINE,params,native)
            vertex,joints,fitted = surface(runtime,q,roots)
            after = fitted[:,chain][:,:,:3,3]
            screen = [np.linalg.norm(project(p[:,1:],focal,center)-landmarks,axis=2) for p in (points,after)]
            depth = [np.diff(p[:,1:,2]-p[:,:1,2],n=2,axis=0) for p in (points,after)]
            steps = [angular_steps(p,chain) for p in (baseline,fitted)]
            link_steps = [np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(2),-1.,1.)))
                          for u in (unit(np.diff(points,axis=1)),unit(np.diff(after,axis=1)))]
            overlap = forearm_inside_torso(fitted,vertex,faces,focal) & ~forearm_inside_torso(baseline,mesh[keys],faces,focal)
            stationary = np.union1d(sole,anchor_hand)
            drift = np.linalg.norm(vertex[:,stationary]-mesh[keys][:,stationary],axis=2).max()
            floor_gap = (vertex[:,hand]@n-floor).min(1)
            record = dict(side=label,frames=frames[keys[[0,-1]]].tolist(),corroborated_frames=corroborated,
                          elbow_error_px=[float(np.median(s[:,0])) for s in screen],
                          wrist_error_px=[float(np.median(s[:,1])) for s in screen],
                          peak_deg=[float(s.max()) for s in steps],
                          peak_joint_deg=[np.max(s,axis=0).tolist() for s in steps],
                          peak_link_deg=[np.max(s,axis=0).tolist() for s in link_steps],
                          peak_link_frames=[frames[keys[s.argmax(axis=0)+1]].tolist() for s in link_steps],
                          peak_depth_change_mm=[float(1000*abs(d).max()) for d in depth],
                          planted_surface_shift_mm=float(1000*drift),
                          supported_hand_height_change_mm=float(1000*abs(floor_gap-clearance)[pads].max()),
                          lowest_hand_mm=float(1000*floor_gap.min()),new_overlap=int(overlap.sum()))
            extra_wrist_error = np.quantile(screen[1][:,1]-screen[0][:,1],.9)
            if (record['elbow_error_px'][1]>.88*record['elbow_error_px'][0]
                    or extra_wrist_error>.036*size or drift>.00035 or overlap.any()
                    or np.min(floor_gap-np.minimum(0.,clearance))<-.004
                    or record['supported_hand_height_change_mm']>9.
                    or record['peak_deg'][1]>1.02*old_peak
                    or np.abs(after-aim).max()>.0001):
                rejected.append(record)
                continue
            params['poses'][keys],mesh[keys],world[keys] = q,vertex,fitted
            geometry['joints_camera'][keys] = joints
            applied.append(record)
    if applied:
        save_result(folder,params,geometry,motion)
    return dict(applied=applied,rejected=rejected)


if __name__=='__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    (body/'free_arm_depth_report.json').write_text(json.dumps(refine(body),indent=2),encoding='utf8')
