"""Recover a lifting arm when its wrist is visible and its elbow is hidden."""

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
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.resting_body import project, unit


def visible_elbow_path(points, pixels, focal, center, size, envelope, fps):
    shoulder, elbow, wrist = np.moveaxis(points,1,0)
    axis = unit(wrist-shoulder)
    upper = elbow-shoulder
    along = (upper*axis).sum(1)
    radial = upper-along[:,None]*axis
    pole = unit(radial)
    across = np.cross(axis,pole)
    angles = np.deg2rad(np.arange(-110.,112.,2.))
    angle = envelope[:,None]*angles
    choices = (shoulder+along[:,None]*axis)[:,None]+np.linalg.norm(radial,axis=1)[:,None,None]*(
        np.cos(angle)[...,None]*pole[:,None]+np.sin(angle)[...,None]*across[:,None])
    error = np.linalg.norm(project(choices,focal,center)-pixels[:,None],axis=2)
    costs = error**2 + (.014*size*angle)**2
    # Rotating the elbow plane around a nearly straight arm can improve the
    # landmarks while creating an abrupt bend a frame later. Evaluate each
    # transition in actual upper-arm and forearm directions.
    links = np.stack((unit(choices-shoulder[:,None]),unit(wrist[:,None]-choices)),axis=1)
    original = unit(np.diff(points,axis=1))
    original_steps = np.arccos(np.clip((original[1:]*original[:-1]).sum(2),-1.,1.))
    slack = np.deg2rad(1.8*30./fps)
    previous = np.empty(costs.shape,int)
    score = costs[0]
    for i in range(1,len(points)):
        change = angle[i][None,:]-angle[i-1][:,None]
        economy = score[:,None]+(.18*size*change)**2
        cosine = links[i-1]@links[i].transpose(0,2,1)
        limit = np.cos(original_steps[i-1]+slack)
        economy[(cosine<limit[:,None,None]).any(0)] = np.inf
        previous[i] = economy.argmin(0)
        score = costs[i]+economy.min(0)
    selected = np.empty(len(points),int)
    selected[-1] = score.argmin()
    for i in range(len(points)-1,0,-1):
        selected[i-1] = previous[i,selected[i]]
    return choices[np.arange(len(points)),selected]


def reconstruct(poses, roots, native, original, chain, goals, elbow_pixels, focal, center, size,
                fps, weight=None):
    guide = (visible_elbow_path(original[:,list(chain)][:,:,:3,3], elbow_pixels, focal, center,
                                size, weight, fps) if weight is not None else None)
    prior_elbow = None
    for i, (pose, frame, target) in enumerate(zip(poses,original,goals)):
        shoulder, elbow, wrist = frame[list(chain),:3,3]
        a, b = np.linalg.norm(elbow-shoulder), np.linalg.norm(wrist-elbow)
        axis = unit(target-shoulder)
        d = np.linalg.norm(target-shoulder)
        if d >= a+b-.001 or d <= abs(a-b)+.001:
            return False
        if guide is not None:
            goal = guide[i]
        else:
            along = (a*a-b*b+d*d)/(2*d)
            radius = np.sqrt(max(0.,a*a-along*along))
            if prior_elbow is None:
                current_axis = unit(wrist-shoulder)
                pole = unit(elbow-shoulder-current_axis*((elbow-shoulder)@current_axis))
                hint = between(current_axis,axis)@pole
            else:
                relative = prior_elbow-shoulder
                hint = unit(relative-axis*(relative@axis))
            across = np.cross(axis,hint)
            angles = np.deg2rad(np.linspace(-88.,88.,89))
            poles = np.cos(angles[:,None])*hint + np.sin(angles[:,None])*across
            candidates = shoulder+axis*along+radius*poles
            distances = np.linalg.norm(project(candidates,focal,center)-elbow_pixels[i],axis=1)
            goal = candidates[np.argmin(distances**2 + (.06*size*angles)**2)]
        prior_elbow = goal
        upper = between(elbow-shoulder,goal-shoulder)@frame[chain[0],:3,:3]
        lower = between(wrist-elbow,target-goal)@frame[chain[1],:3,:3]
        for node, rot in zip(chain,(upper,lower,frame[chain[2],:3,:3])):
            set_world(pose,world_fk(pose,roots[i],native),node,rot,native)
    return True


def peak_steps(world, chain):
    turns = world[:,chain,:3,:3]
    delta = turns[1:]@turns[:-1].transpose(0,1,3,2)
    return float(np.degrees(Rotation.from_matrix(delta.reshape(-1,3,3)).magnitude()).max())


def refine(folder):
    witness = folder/'knee_sapiens.npz'
    palms = folder/'palm_support_report.json'
    if not witness.is_file() or not palms.is_file():
        return {'applied': []}
    held = read(palms)['applied']
    if not held:
        return {'applied': []}
    alt = archive(witness)
    params = archive(folder/'final_parameters.npz')
    frames = params['source_frames']
    measured = alt['source_frames']
    mapping = np.searchsorted(frames,measured)
    if np.any(mapping>=len(frames)) or not np.array_equal(frames[mapping],measured):
        return {'applied': []}
    evidence = np.zeros((len(frames),*alt['xyc'].shape[1:]),dtype=alt['xyc'].dtype)
    evidence[mapping] = alt['xyc']
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    motion = archive(folder/'solved/transforms.npz')
    geometry = archive(folder/'solved/geometry.npz')
    m = read(folder/'manifest.json')
    world = motion['transforms']
    mesh = geometry['vertices_camera']
    n, focal, center, fps = support['ground_normal'],m['focal_px'],np.asarray(m['image_size'])/2,m['fps']
    rows = read(folder/'observations.json')
    xy, scores = np.asarray([r['xy'] for r in rows]),np.asarray([r['scores'] for r in rows])
    a, b = xy[:,[5,6]].mean(1),xy[:,[11,12]].mean(1)
    size = np.median(np.linalg.norm(a-b,axis=1))
    if size < 40:
        return {'applied': []}
    all_sol = np.union1d(support['sole_left'],support['sole_right'])
    torso = world[:,4,:3,3]-world[:,1,:3,3]
    horizontal = abs(unit(torso)@n) < .48
    skin_names = read(folder/'skin_joint_names.json')
    skin = archive(folder/'skinning.npz')['weights']
    faces = torso_faces(np.asarray(read(folder/'topology.json')),skin,skin_names)
    runtime = None
    accepted, rejected = [], []
    for side, chain in enumerate(ARM_CHAINS):
        label, opposite = ('left','right')[side],('right','left')[side]
        other_chain = ARM_CHAINS[1-side]
        other_contact = np.zeros(len(frames),bool)
        own_contact = np.zeros(len(frames),bool)
        releases = []
        for hold in held:
            if hold['side'] == opposite:
                other_contact[hold['start']:hold['end']+1] = True
            elif hold['side'] == label:
                own_contact[hold['start']:hold['end']+1] = True
                releases.append(hold['end']+1)
        if not releases or not other_contact.any():
            continue
        wrist_id = (62,41)[side]
        wrist = evidence[:,wrist_id,:2]
        elbow = evidence[:,7+side,:2]
        carrier = world[:,list(other_chain[:2])][:,:,:3,3]
        near_shoulder, near_elbow = np.moveaxis(carrier,1,0)
        upper_arm = near_elbow-near_shoulder
        near_image = project(near_shoulder,focal,center)
        elbow_image = project(near_elbow,focal,center)
        direction = elbow_image-near_image
        along = ((wrist-near_image)*direction).sum(1)/np.maximum((direction**2).sum(1),1.e-8)
        distance = np.linalg.norm(wrist-(near_image+along[:,None]*direction),axis=1)
        corroborated = np.linalg.norm(xy[:,9+side]-wrist,axis=1) < .19*size
        usable = horizontal & other_contact & ~own_contact & corroborated & (along>.18) & (along<.95)
        usable &= (distance<.18*size) & (evidence[:,wrist_id,2]>.64)
        usable &= scores[:,9+side]<4.4
        lifted = world[:,chain[-1],:3,3]@n-float(support['ground_offset']) > .09
        visible = horizontal & other_contact & ~own_contact & lifted
        visible &= (evidence[:,[7+side,wrist_id],2].min(1)>.70)
        visible &= scores[:,[7+side,9+side]].min(1)>4.0
        visible &= np.linalg.norm(xy[:,7+side]-elbow,axis=1)<.08*size
        visible &= np.linalg.norm(xy[:,9+side]-wrist,axis=1)<.08*size
        phases = [(lo,hi,False) for lo,hi in runs(usable)
                  if any(0<=lo-release<=max(3,round(.16*fps)) for release in releases)]
        phases += [(lo,hi,True) for lo,hi in runs(visible)]
        for lo,hi,visible_elbow in sorted(phases):
            if hi-lo < max(7,round(.27*fps)):
                continue
            sample = slice(lo,hi)
            before = world[sample].copy()
            weight = None
            if visible_elbow:
                # A well-observed reach only needs the elbow plane fitted.
                # Keep the already tracked wrist in world space.
                goals = before[:,chain[-1],:3,3]
                guide = .5*(elbow[sample]+xy[sample,7+side])
                keys = np.arange(lo,hi)
                weight = np.clip((keys-lo)/max(4,.30*fps),0.,1.)
                if hi<len(frames):
                    weight = np.minimum(weight,(hi-1-keys)/max(4,.30*fps))
                weight *= weight*(3.-2.*weight)
            else:
                upper = near_shoulder[sample]+along[sample,None]*upper_arm[sample]
                # The wrist ray falls on the supporting upper arm. Keep the wrist
                # just behind its centreline, where the hand can wrap around it.
                thickness = np.linalg.norm(upper_arm[sample],axis=1)
                depth = upper[:,2]+.24*thickness
                goals = np.column_stack(((wrist[sample]-center)*depth[:,None]/focal,depth))
                guide = elbow[sample]
            roots = params['translation'][sample]
            poses = params['poses'][sample].copy()
            if not reconstruct(poses,roots,native,before,chain,goals,guide,focal,center,size,fps,weight):
                continue
            if runtime is None:
                sys.path.insert(0,str(ENGINE))
                from reference_pose.native_surface import decoder, save_result, surface
                runtime = decoder(ENGINE,params,native)
            vertex, joint, fitted = surface(runtime,poses,roots)
            steps = [peak_steps(clip,chain) for clip in (before,fitted)]
            point, reference = (chain[1],guide) if visible_elbow else (chain[-1],wrist[sample])
            old_px, new_px = [np.linalg.norm(project(clip[:,point,:3,3],focal,center)-reference,axis=1)
                              for clip in (before,fitted)]
            sole = np.linalg.norm(vertex[:,all_sol]-mesh[sample][:,all_sol],axis=-1).max()
            inside = forearm_inside_torso(fitted,vertex,faces,focal)
            overlap = inside & ~forearm_inside_torso(before,mesh[sample],faces,focal)
            record = dict(side=label,frames=[int(frames[lo]),int(frames[hi-1])],
                          visible_elbow=visible_elbow,
                          witness_error_px=[float(np.median(old_px)),float(np.median(new_px))],
                          max_angular_step_deg=steps, sole_shift_mm=float(1000*sole),
                          new_overlap=int(overlap[:,side].sum()))
            step_allowance = .6 if visible_elbow else 3.
            if (np.median(new_px) > .78*np.median(old_px) or steps[1] > steps[0]+step_allowance
                    or sole > .0001 or overlap.any()
                    or (lo>0 and peak_steps(np.concatenate((world[lo-1:lo],fitted[:1])),chain)
                        > (18 if visible_elbow else 125))
                    or (hi<len(frames) and peak_steps(np.concatenate((fitted[-1:],world[hi:hi+1])),chain) > 25)):
                rejected.append(record)
                continue
            params['poses'][sample], mesh[sample], world[sample] = poses,vertex,fitted
            geometry['joints_camera'][sample] = joint
            accepted.append(record)
    if accepted:
        save_result(folder,params,geometry,motion)
    return {'applied': accepted, 'rejected': rejected}


if __name__ == '__main__':
    root = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    (root/'braced_arm_report.json').write_text(json.dumps(refine(root),indent=2),encoding='utf8')
