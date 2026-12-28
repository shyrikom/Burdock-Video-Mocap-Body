"""Fit the palm and digits to an observed flat support during an inversion."""
import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mha_reference.paths import ENGINE
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.resting_body import unit
from research.trial_pan_palm_support import archive, read, place_wrist


def wrist_patch(xy, scores, side, fps, size):
    wrist = xy[:, 9+side]
    ids = (91, 112)[side]+np.array([8, 12, 16, 20])
    tip = np.median(xy[:, ids], axis=1)
    front = xy[:, 9+side, 1]-xy[:, 5+side, 1] > .14*size
    measured = (scores[:, 9+side] > 3.6) & ((scores[:, ids] > 3.5).sum(1) >= 3)
    hand = tip-wrist
    patch = (abs(hand[:, 1]) < .32*np.linalg.norm(hand, axis=1))
    edge_speed = np.linalg.norm(np.diff(wrist,axis=0),axis=1)*fps/size
    stable = np.minimum(np.r_[np.inf, edge_speed], np.r_[edge_speed, np.inf]) < .51
    return front & measured & patch, stable


def observed_support(xy, scores, positions, height, side, fps, size, normal):
    inverted = (positions[:, 4]-positions[:, 1])@normal < -.04
    patch, stable = wrist_patch(xy,scores,side,fps,size)
    opposite, opposite_stable = wrist_patch(xy,scores,1-side,fps,size)
    # A second flat, stationary hand supports keeping the interval when
    # estimated depth sends one hand through the floor.
    depth_limit = np.where(opposite & opposite_stable,-.125,-.08)
    near = (height > depth_limit) & (height < .075)
    evidence = inverted & patch & near & stable
    # In a crawl or a plank the torso is horizontal. Finger tips may be
    # obscured at ground level. Require both visible, weight-bearing arms
    # before using the clearly tracked wrists in place of the finger tips.
    trunk = positions[:,4]-positions[:,1]
    horizontal = abs(unit(trunk)@normal) < .48
    weight_bearing = []
    for arm_side, chain in enumerate(ARM_CHAINS):
        shoulder, elbow, wrist = np.moveaxis(positions[:,chain],1,0)
        upper, lower = elbow-shoulder, wrist-elbow
        vertical = -(unit(wrist-shoulder)@normal) > .59
        extended = (unit(upper)*unit(lower)).sum(axis=1) > .53
        arm_scores = (scores[:,9+arm_side] > 3.45) & (scores[:,7+arm_side] > 3.15)
        below_shoulder = xy[:,9+arm_side,1]-xy[:,5+arm_side,1] > .10*size
        weight_bearing.append(vertical & extended & arm_scores & below_shoulder)
    straight = weight_bearing[0] & weight_bearing[1]
    braced = horizontal & straight & stable & opposite_stable & (height > -.105) & (height < .042)
    visible_palms = horizontal & straight & patch & opposite & stable & opposite_stable
    visible_palms &= (height > -.055) & (height < .065)
    paired = np.zeros(len(positions), dtype=bool)
    for lo, hi in runs(braced | visible_palms):
        near_floor = np.count_nonzero(height[lo:hi] < .022) >= 3
        two_visible_patches = np.count_nonzero(visible_palms[lo:hi]) >= max(4, round(.16*fps))
        if hi-lo >= max(5, round(.20*fps)) and (near_floor or two_visible_patches):
            paired[lo:hi] = True
    evidence |= paired
    # Keep a previously observed palm when the other hand leaves the ground.
    # Anchor propagation to the same image patch and to a load-bearing arm.
    # A quiet wrist elsewhere cannot start a new hold by itself.
    wrists = xy[:, 9+side]
    can_hold = horizontal & weight_bearing[side] & stable & (height > -.145)
    can_hold &= (height < .035) | (patch & (height < .065))
    anchor_count = max(3, round(.12*fps))
    for lo, hi in runs(paired):
        for boundary, step, seed in ((lo-1, -1, wrists[lo:lo+anchor_count]),
                                     (hi, 1, wrists[hi-anchor_count:hi])):
            anchor = np.median(seed, axis=0)
            radius = .022*size
            if np.linalg.norm(seed-anchor, axis=1).max() > radius:
                continue
            frame = boundary
            while (0 <= frame < len(wrists) and can_hold[frame]
                   and np.linalg.norm(wrists[frame]-anchor) <= radius):
                evidence[frame] = True
                frame += step
    # A single noisy height or speed reading cannot cancel a visible hold.
    bridge = (inverted[1:-1] & patch[1:-1]) | (horizontal[1:-1] & straight[1:-1])
    evidence[1:-1] |= evidence[:-2] & evidence[2:] & bridge
    return [(lo, hi) for lo, hi in runs(evidence) if hi-lo >= max(4, round(.13*fps))]


def constrain_wrist_to_reach(chain_points, target, normal):
    shoulder, elbow, wrist = chain_points
    reach = np.linalg.norm(elbow-shoulder) + np.linalg.norm(wrist-elbow) - .002
    delta = target-shoulder
    depth = delta@normal
    radial = delta-depth*normal
    length = np.linalg.norm(radial)
    limit = np.sqrt(max(0., reach**2-depth**2))
    if length > limit and abs(depth) < reach:
        return shoulder+depth*normal+radial*(limit/length)
    return target


def lower_shoulder_for_contact(pose, world, clavicle, chain, target, normal, native):
    shoulder, elbow, wrist = world[list(chain),:3,3]
    reach = np.linalg.norm(elbow-shoulder)+np.linalg.norm(wrist-elbow)
    excess = (shoulder-target)@normal-reach
    if excess < -.003:
        return
    pivot = world[clavicle,:3,3]
    original = shoulder-pivot
    length = np.linalg.norm(original)
    along = np.clip(original@normal-excess-.004, -.98*length, .98*length)
    tangent = original-(original@normal)*normal
    if np.linalg.norm(tangent) < .04*length:
        return
    goal = tangent/np.linalg.norm(tangent)*np.sqrt(length**2-along**2)+along*normal
    correction = Rotation.from_matrix(between(original,goal)).as_rotvec()
    magnitude = np.linalg.norm(correction)
    correction *= min(1., np.radians(19.)/max(magnitude,1.e-8))
    set_world(pose,world,clavicle,Rotation.from_rotvec(correction).as_matrix()@world[clavicle,:3,:3],native)


def refine(folder):
    manifest = read(folder/'manifest.json')
    params = archive(folder/'final_parameters.npz')
    native = archive(folder/'native_cache.npz')
    geometry = archive(folder/'solved/geometry.npz')
    motion = archive(folder/'solved/transforms.npz')
    support = archive(folder/'support.npz')
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    world = motion['transforms']
    pos = world[:, :, :3, 3]
    old = geometry['vertices_camera']
    heights = old @ normal - floor
    names = read(folder/'joint_names.json')
    skin_names = read(folder/'skin_joint_names.json')
    skin = archive(folder/'skinning.npz')['weights']
    obs = read(folder/'observations.json')
    xy = np.array([row['xy'] for row in obs])
    scores = np.array([row['scores'] for row in obs])
    size = np.median(np.linalg.norm(xy[:, [5,6]].mean(1)-xy[:, [11,12]].mean(1), axis=1)
                     + np.linalg.norm(xy[:, 11:13]-xy[:, 13:15], axis=2).mean(1)
                     + np.linalg.norm(xy[:, 13:15]-xy[:, 15:17], axis=2).mean(1))
    runtime = None
    poses = params['poses'].copy()
    center = np.asarray(manifest['image_size'])/2
    focal = manifest['focal_px']
    result = []
    rejected = []
    for side, chain in enumerate(ARM_CHAINS):
        label = ('Left','Right')[side]
        clavicle = names.index(label+'Shoulder')
        columns = [i for i,k in enumerate(skin_names) if k.startswith(label+'Hand')]
        ids = np.flatnonzero(skin[:, columns].sum(1) > .75)
        middle, index, pinky = [names.index(label+'Hand'+digit+'2') for digit in ('Middle','Index','Pinky')]
        fingers = [[i for i,k in enumerate(names) if k.startswith(label+'Hand'+digit)]
                   for digit in ('Thumb','Index','Middle','Ring','Pinky')]
        lower_skin = [skin_names.index(label+'Hand'+digit+'1') for digit in ('Index','Middle','Ring','Pinky')]
        lower_skin.append(skin_names.index(label+'Hand'))
        palm = np.flatnonzero(skin[:, lower_skin].sum(1) > .76)
        holds = observed_support(xy,scores,pos,heights[:,ids].min(1),side,manifest['fps'],size,normal)
        for lo, hi in holds:
            if runtime is None:
                sys.path.insert(0, str(ENGINE))
                from reference_pose.native_surface import decoder, surface
                runtime = decoder(ENGINE, params, native)
            transition = max(3, round(.14*manifest['fps']))
            keys = np.arange(max(0,lo-transition), min(len(poses),hi+transition))
            weights = np.clip(1-np.maximum(lo-keys,keys-hi+1)/(transition+1),0,1)
            weights = weights**3*(10+weights*(-15+6*weights))
            sample = poses[keys].copy()
            hold = (keys>=lo)&(keys<hi)
            tabletop = np.median(abs(unit(pos[lo:hi,4]-pos[lo:hi,1])@normal)) < .48
            # A hand penetrating well below the soles can still project at the
            # correct wrist pixel. Re-estimate its depth from the observed hold.
            planted_pixels = xy[lo:hi,9+side]
            anchor = np.median(planted_pixels,axis=0)
            steady_patch = (tabletop and np.quantile(
                np.linalg.norm(planted_pixels-anchor,axis=1),.9) < .027*size)
            recover_depth = steady_patch and np.median(heights[lo:hi][:,ids].min(1)) < -.045
            for i, index_in_source in enumerate(keys):
                if tabletop and not hold[i]:
                    continue
                f = index_in_source
                t = params['translation'][f]
                q = sample[i]
                w = world_fk(q,t,native)
                palm_normal = np.cross(pos[f,middle]-pos[f,chain[-1]],pos[f,index]-pos[f,pinky])
                up = normal if palm_normal@normal >= 0 else -normal
                rot = Rotation.from_matrix(between(palm_normal,up)).as_rotvec()
                set_world(q,w,chain[-1],Rotation.from_rotvec(rot*weights[i]).as_matrix()@w[chain[-1],:3,:3],native)
                for finger in fingers:
                    for joint, child in zip(finger, finger[1:]):
                        current = world_fk(q,t,native)
                        direction = current[child,:3,3]-current[joint,:3,3]
                        tangent = direction-(direction@normal)*normal
                        # A vertical digit does not give a reliable azimuth.
                        if np.linalg.norm(tangent) < .3*np.linalg.norm(direction):
                            tangent = between(palm_normal,up)@(pos[f,middle]-pos[f,chain[-1]])
                        flatten = Rotation.from_matrix(between(direction,tangent)).as_rotvec()
                        set_world(q,current,joint,Rotation.from_rotvec(flatten*weights[i]).as_matrix()
                                  @current[joint,:3,:3],native)
            if tabletop:
                # Carry the contact's local angular correction into release.
                # Recomputing a flat palm from a lifting wrist can reverse its normal.
                digits = [joint-1 for finger in fingers for joint in finger[:-1]]
                channels = [chain[-1]-1, *digits]
                for i in np.flatnonzero(~hold):
                    edge = int(np.clip(keys[i],lo,hi-1)-keys[0])
                    relative = sample[edge,channels]@poses[keys[edge],channels].transpose(0,2,1)
                    turn = Rotation.from_matrix(relative).as_rotvec()*weights[i]
                    sample[i,channels] = Rotation.from_rotvec(turn).as_matrix()@poses[keys[i],channels]
            vertex, _, skin_motion = surface(runtime,sample,params['translation'][keys])
            clearance = vertex[:,ids]@normal-floor
            wrist = skin_motion[:,chain[-1],:3,3]
            offset = (.003-clearance.min(1))*weights
            outside_hold = (keys<lo)|(keys>=hi)
            offset[outside_hold] = np.maximum(0., offset[outside_hold])
            placement = np.zeros((len(keys),3))
            order = np.r_[np.flatnonzero(hold),np.flatnonzero(~hold)] if tabletop else np.arange(len(keys))
            for i in order:
                f = keys[i]
                if (hold[i] or not tabletop) and (clearance[i]+offset[i]).min() < -.001:
                    offset[i] = .001-clearance[i].min()
                goal = wrist[i]+normal*offset[i]
                if tabletop and outside_hold[i]:
                    edge = int(np.clip(f,lo,hi-1))
                    adjacent = edge+(1 if f>=hi else -1)
                    visible_step = np.linalg.norm(xy[adjacent,9+side]-xy[edge,9+side])
                    if visible_step < .085*size*30./manifest['fps']:
                        # Keep the stance position correction through the
                        # observed liftoff, fading it relative to the moving
                        # wrist. Dropping it at the boundary can snap the elbow.
                        shift = placement[edge-keys[0]]*weights[i]
                        shift += normal*max(0.,.002-clearance[i].min()-shift@normal)
                        goal = wrist[i]+shift
                # Keep the observed wrist image location when the floor moves it in depth.
                pix = anchor if recover_depth and hold[i] else wrist[i,:2]*focal/wrist[i,2]+center
                ray = np.r_[(pix-center)/focal,1.]
                cosine = ray@normal
                if abs(cosine) > 1.e-5 and (goal@normal)/cosine > 0:
                    ray_goal = ray*((goal@normal)/cosine)
                    tangent = ray_goal-goal
                    limit = .025
                    if steady_patch and hold[i]:
                        arm = skin_motion[i,list(chain),:3,3]
                        limit = (.80 if recover_depth else .10)*np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
                    goal += tangent*min(1,limit/max(np.linalg.norm(tangent),1.e-8))
                t = params['translation'][f]
                lower_shoulder_for_contact(sample[i],skin_motion[i],clavicle,chain,goal,normal,native)
                aligned = world_fk(sample[i],t,native)
                goal = constrain_wrist_to_reach(aligned[list(chain),:3,3],goal,normal)
                aligned[chain[-1],:3,:3] = skin_motion[i,chain[-1],:3,:3]
                place_wrist(sample[i],t,native,aligned,chain,goal)
                if tabletop and hold[i]:
                    placement[i] = world_fk(sample[i],t,native)[chain[-1],:3,3]-wrist[i]
            vertex, _, fit = surface(runtime,sample,params['translation'][keys])
            chosen = np.flatnonzero((keys>=lo)&(keys<hi))
            before = heights[keys[chosen]]
            after = vertex[chosen]@normal-floor
            wrist_before = pos[keys[chosen],chain[-1]]
            wrist_after = fit[chosen,chain[-1],:3,3]
            expected = xy[keys[chosen],9+side]
            project = lambda point: point[:,:2]*focal/point[:,2:]+center
            prior_error = np.linalg.norm(project(wrist_before)-expected,axis=1)
            new_error = np.linalg.norm(project(wrist_after)-expected,axis=1)
            added_error = new_error-prior_error
            worst_reprojection = float(added_error.max())
            typical_reprojection = float(np.quantile(added_error,.9)) if steady_patch else worst_reprojection
            record = dict(side=label.lower(),start=int(lo),end=int(hi-1),reestimated_depth=bool(recover_depth))
            tolerance = .054 if steady_patch else .04
            if typical_reprojection > tolerance*size or worst_reprojection > .06*size:
                rejected.append(dict(record, reason='wrist_projection', added_error_px=worst_reprojection,
                                     typical_added_error_px=typical_reprojection, body_size_px=float(size)))
                continue
            min_before = float(before[:,ids].min())
            min_after = float(after[:,ids].min())
            if min_after < -.002 or np.max(after[:,ids].min(1)) > .010:
                chosen_heights = after[:,ids].min(1)
                rejected.append(dict(record, reason='surface_height',
                                     low_mm=min_after*1000, high_mm=float(chosen_heights.max()*1000),
                                     high_frames=keys[chosen][chosen_heights>.010].tolist()))
                continue
            lower = [float(np.quantile(value[:,palm],.12)*1000) for value in (before,after)]
            if min_before > -.008 and lower[0]-lower[1] < 2.:
                rejected.append(dict(record, reason='already_close', lower_palm_mm=lower))
                continue
            record.update(keep_wrist_orientation=True, minimum_hand_mm=[1000*min_before,1000*min_after],
                          lower_palm_mm=lower, added_wrist_error_px=worst_reprojection)
            result.append(record)
            poses[keys] = sample
    changed = np.any(poses != params['poses'], axis=(1,2,3))
    if not changed.any():
        return {'applied': [], 'rejected': rejected}
    from reference_pose.native_surface import save_result
    vertices, joints, transforms = surface(runtime,poses[changed],params['translation'][changed])
    soles = np.union1d(support['sole_left'],support['sole_right'])
    sole_shift = np.linalg.norm(vertices[:,soles]-old[changed][:,soles],axis=-1).max()
    torso = torso_faces(np.asarray(read(folder/'topology.json')),skin,skin_names)
    old_inside = forearm_inside_torso(world[changed],old[changed],torso,focal)
    new_inside = forearm_inside_torso(transforms,vertices,torso,focal)
    first,last = np.flatnonzero(changed)[[0,-1]]
    margin = slice(max(0,first-1),min(len(world),last+2))
    trial_world = world.copy()
    trial_world[changed] = transforms
    steps = [angular_steps(trial_world[margin],chain) for chain in ARM_CHAINS]
    prior_steps = [angular_steps(world[margin],chain) for chain in ARM_CHAINS]
    extra_step = max(new.max()-previous.max() for new,previous in zip(steps,prior_steps))
    if sole_shift > .0001 or np.any(new_inside & ~old_inside) or extra_step > 11.:
        return dict(applied=[], reason='surface_or_continuity_check', candidates=result, rejected=rejected,
                    sole_shift_mm=float(sole_shift*1000), added_angular_step_deg=float(extra_step),
                    peak_steps=[dict(before=[round(float(previous.max()),2),int(margin.start+np.argmax(previous)//3+1)],
                                     after=[round(float(new.max()),2),int(margin.start+np.argmax(new)//3+1)])
                                for new,previous in zip(steps,prior_steps)],
                    new_torso_overlap=np.argwhere(new_inside & ~old_inside).tolist())
    params['poses'] = poses
    geometry['vertices_camera'][changed] = vertices
    geometry['joints_camera'][changed] = joints
    motion['transforms'][changed] = transforms
    save_result(folder,params,geometry,motion)
    return {'applied': result, 'rejected': rejected}


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP','body')
    report = refine(folder)
    if report['applied']:
        existing = read(folder/'palm_support_report.json')
        protected = []
        for old in existing['applied']:
            overlap = any(new['side'] == old['side'] and new['start'] <= old['end']
                          and old['start'] <= new['end'] for new in report['applied'])
            if not overlap:
                protected.append(old)
        existing['applied'] = protected + report['applied']
        (folder/'palm_support_report.json').write_text(json.dumps(existing,indent=2),encoding='utf8')
    (folder/'open_palm_support_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
