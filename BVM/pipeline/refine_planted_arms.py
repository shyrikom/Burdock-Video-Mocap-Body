"""Reconstruct the elbow around an observed stationary palm."""

import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.resting_body import project, unit


def reachable_anchor(anchor, shoulders, length, normal, maximum_shift):
    """Find a shared reachable wrist on the plane of the proposed wrist."""
    original = anchor.copy()
    for _ in range(24):
        delta = anchor-shoulders
        vertical = delta@normal
        if np.any(abs(vertical)>=length):
            return None
        flat = delta-vertical[:,None]*normal
        radius = np.sqrt(length*length-vertical*vertical)
        distance = np.linalg.norm(flat,axis=1)
        excess = distance-radius
        i = int(excess.argmax())
        if excess[i] <= .000015:
            return anchor if np.linalg.norm(anchor-original) <= maximum_shift else None
        anchor -= flat[i]*(excess[i]/distance[i])
    return None


def link_frames(upper, lower, axis, pole):
    normal = unit(np.cross(axis,pole))
    return np.stack([np.stack((d,np.cross(normal,d),normal),axis=-1)
                     for d in (unit(upper),unit(lower))],axis=1)


def target_arm(points, turns, goal, focal, center, observed, size):
    """Solve the elbow on the bend circle and keep its anatomical plane continuous."""
    shoulder, elbow, original_wrist = np.moveaxis(points,1,0)
    upper, lower = elbow-shoulder,original_wrist-elbow
    a,b = np.linalg.norm(upper,axis=1),np.linalg.norm(lower,axis=1)
    axis_old = unit(original_wrist-shoulder)
    pole_old = unit(upper-(upper*axis_old).sum(1)[:,None]*axis_old)
    usable = np.linalg.norm(pole_old,axis=1)>.5
    if np.count_nonzero(usable)<3:
        return None
    axis = unit(goal-shoulder)
    length = np.linalg.norm(goal-shoulder,axis=1)
    along = (a*a-b*b+length*length)/(2*length)
    radius = np.sqrt(np.maximum(0.,a*a-along*along))
    mid = len(points)//2
    base_axis = axis[mid]
    transported = np.array([between(old,base_axis)@pole for old,pole in zip(axis_old[usable],pole_old[usable])])
    median = unit(np.median(transported,axis=0))
    if np.linalg.norm(median) < .5:
        return None
    angles = np.deg2rad(np.linspace(-65.,65.,53))
    variants = Rotation.from_rotvec(angles[:,None]*base_axis).apply(median)
    guide = np.array([variants@between(base_axis,current).T for current in axis])
    elbows = (shoulder+along[:,None]*axis)[:,None]+radius[:,None,None]*guide
    screen = np.linalg.norm(project(elbows,focal,center)-observed[:,None],axis=2)
    choice = (np.median(screen,axis=0)+.015*size*abs(angles)).argmin()
    e = elbows[:,choice]
    poles = guide[:,choice]
    new_frames = link_frames(e-shoulder,goal-e,axis,poles)
    old_frames = link_frames(upper[usable],lower[usable],axis_old[usable],pole_old[usable])
    offsets = old_frames.transpose(0,1,3,2)@turns[usable,:2]
    # Rotation about a straightened arm contributes almost no positional
    # evidence. Preserve the median twist in its anatomical frame.
    relative = np.stack([Rotation.from_matrix(offsets[:,j]).mean().as_matrix() for j in range(2)])
    return new_frames@relative


def refine(folder):
    contact_file = folder/'palm_support_report.json'
    if not contact_file.is_file():
        return {'applied': []}
    contacts = read(contact_file).get('applied',[])
    if not contacts:
        return {'applied': []}
    params = archive(folder/'final_parameters.npz')
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    geometry = archive(folder/'solved/geometry.npz')
    motion = archive(folder/'solved/transforms.npz')
    manifest = read(folder/'manifest.json')
    observations = read(folder/'observations.json')
    frames = params['source_frames']
    if not np.array_equal(frames,[row['frame'] for row in observations]):
        return {'applied': []}
    xy = np.array([row['xy'] for row in observations])
    scores = np.array([row['scores'] for row in observations])
    focal, center, fps = manifest['focal_px'],np.asarray(manifest['image_size'])/2,manifest['fps']
    world, mesh = motion['transforms'], geometry['vertices_camera']
    n, floor = support['ground_normal'],float(support['ground_offset'])
    torso = world[:,4,:3,3]-world[:,1,:3,3]
    size = np.median(np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1),axis=1))
    skin = archive(folder/'skinning.npz')['weights']
    names = read(folder/'skin_joint_names.json')
    faces = torso_faces(np.asarray(read(folder/'topology.json')),skin,names)
    sole = np.union1d(support['sole_left'],support['sole_right'])
    runtime = None
    accepted, rejected = [], []
    for item in contacts:
        lo, hi = item['start'],item['end']+1
        if hi-lo < max(12,round(.52*fps)) or hi>len(frames):
            continue
        side = int(item['side']=='right')
        chain = list(ARM_CHAINS[side])
        wrist_id = 9+side
        wrist_px = xy[:,wrist_id]
        anchor_px = np.median(wrist_px[lo:hi],axis=0)
        radii = np.linalg.norm(wrist_px-anchor_px,axis=1)
        horizontal = abs(unit(torso)@n)<.49
        if np.quantile(radii[lo:hi],.90)>.050*size or np.mean(horizontal[lo:hi])<.93:
            continue
        if np.mean(scores[lo:hi,wrist_id]>3.35)<.75:
            continue
        for _ in range(max(2,round(.42*fps))):
            if hi>=len(frames) or not horizontal[hi] or radii[hi]>.055*size:
                break
            hi += 1
        keys = np.arange(lo,hi)
        baseline = world[keys]
        old_peak = float(angular_steps(baseline,chain).max())
        # With two planted palms and a still wrist in the image, even a
        # smaller angular excursion can be a false change of bend plane.
        both_planted = any(hold['side'] != item['side'] and hold['start'] <= lo
                           and hold['end'] >= hi-1 for hold in contacts)
        stable_wrist = np.quantile(np.linalg.norm(np.diff(wrist_px[lo:hi],axis=0),axis=1),.95)<.016*size
        threshold = 4.4 if both_planted and stable_wrist else 7.5
        if old_peak < threshold*30./fps:
            continue
        label = ('Left','Right')[side]
        columns = [j for j,name in enumerate(names) if name.startswith(label+'Hand')]
        ids = np.flatnonzero(skin[:,columns].sum(1)>.75)
        if runtime is None:
            sys.path.insert(0,str(ENGINE))
            from reference_pose.native_surface import decoder, save_result, surface
            runtime = decoder(ENGINE,params,native)
        q = params['poses'][keys].copy()
        roots = params['translation'][keys]
        points = baseline[:,chain][:,:,:3,3]
        turns = baseline[:,chain,:3,:3]
        palm = Rotation.from_matrix(turns[:,2]).mean().as_matrix()
        joint_names = read(folder/'joint_names.json')
        digits = [i-1 for i,name in enumerate(joint_names) if name.startswith(label+'Hand') and i!=chain[-1]]
        digit_pose = np.stack([Rotation.from_matrix(q[:,j]).mean().as_matrix() for j in digits])
        mid = len(keys)//2
        sample = q[mid].copy()
        sample[digits] = digit_pose
        set_world(sample,baseline[mid],chain[-1],palm,native)
        vertices,_,_ = surface(runtime,sample[None],roots[mid:mid+1])
        anchor = np.median(points[:,2],axis=0)
        height = (vertices[0,ids]@n-floor).min()
        anchor += n*(points[mid,2]@n-anchor@n+.003-height)
        length = np.linalg.norm(np.diff(points,axis=1),axis=2).sum(1)
        # A nearly extended shoulder leaves little reach for several frames.
        # Allow the palm pad a few millimetres of clearance before moving its
        # tangential anchor or redesigning the shoulder trajectory.
        base = anchor.copy()
        for lift in np.arange(9)*.001:
            anchor = reachable_anchor(base+n*lift,points[:,0],length-.0018,n,.065)
            if anchor is not None:
                break
        if anchor is None:
            rejected.append(dict(side=label,reason='no_fixed_reachable_wrist',
                                 initial_wrist_height_mm=float(1000*(base@n-floor))))
            continue
        target = target_arm(points,turns,anchor,focal,center,xy[keys,7+side],size)
        if target is None:
            continue
        positions = np.broadcast_to(palm,(len(keys),1,3,3))
        rotations = np.concatenate((target,positions),axis=1)
        for i in range(len(keys)):
            q[i,digits] = digit_pose
            for node,rotation in zip(chain,rotations[i]):
                set_world(q[i],world_fk(q[i],roots[i],native),node,rotation,native)
        channels = np.array([*(np.asarray(chain)-1),*digits])
        width = max(3.,.20*fps)
        weight = np.ones(len(keys))
        if lo:
            weight = np.minimum(weight,(keys-lo)/width)
        if hi < len(frames):
            weight = np.minimum(weight,(hi-1-keys)/width)
        weight *= weight*(3-2*weight)
        original = params['poses'][keys][:,channels]
        if np.any(weight<1.):
            difference = q[:,channels]@original.transpose(0,1,3,2)
            correction = Rotation.from_matrix(difference.reshape(-1,3,3)).as_rotvec().reshape(len(keys),-1,3)
            turn = Rotation.from_rotvec((correction*weight[:,None,None]).reshape(-1,3)).as_matrix()
            q[:,channels] = turn.reshape(difference.shape)@original
        vertex,joint,fitted = surface(runtime,q,roots)
        new_peak = float(angular_steps(fitted,chain).max())
        before_px,after_px = [project(p[:,chain][:,:,:3,3],focal,center) for p in (baseline,fitted)]
        measured = xy[keys][:,[5+side,7+side,wrist_id]]
        extra = np.linalg.norm(after_px-measured,axis=2)-np.linalg.norm(before_px-measured,axis=2)
        low = (vertex[:,ids]@n-floor).min(1)
        inside = forearm_inside_torso(fitted,vertex,faces,focal)
        new_overlap = np.count_nonzero(inside & ~forearm_inside_torso(baseline,mesh[keys],faces,focal))
        displacement = np.linalg.norm(vertex[:,sole]-mesh[keys][:,sole],axis=2).max()
        record = dict(side=label,frames=frames[keys[[0,-1]]].tolist(),peak_deg=[old_peak,new_peak],
                      palm_range_mm=(1000*np.array([low.min(),low.max()])).tolist(),
                      added_wrist_error_px=float(np.quantile(extra[:,2],.90)),
                      added_elbow_error_px=float(np.quantile(extra[:,1],.90)),
                      new_torso_overlap=int(new_overlap))
        if (new_peak > .80*old_peak or low.min()<-.003 or low[weight>.97].max(initial=0.)>.012
                or record['added_wrist_error_px']>.072*size or record['added_elbow_error_px']>.095*size
                or displacement>.00015 or new_overlap):
            rejected.append(record)
            continue
        params['poses'][keys],mesh[keys],world[keys] = q,vertex,fitted
        geometry['joints_camera'][keys] = joint
        accepted.append(record)
        item['end'] = hi-1
    if accepted:
        save_result(folder,params,geometry,motion)
        metadata = read(contact_file)
        metadata['applied'] = contacts
        contact_file.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return dict(applied=accepted,rejected=rejected)


if __name__=='__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    (body/'planted_arm_report.json').write_text(json.dumps(refine(body),indent=2),encoding='utf-8')
