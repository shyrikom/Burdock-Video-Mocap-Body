"""Refit rigid limbs after image tracks disagree about side or visibility."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_limb_depth import archive, read, world_rotations
from pipeline.refine_supported_alignment import knees_for_fixed_feet
from pipeline.refine_upper_body_evidence import fit_shoulder_line, restore_arms
from pipeline.refine_visible_limb import fit_chain
from reference_pose.apply_reach import apply_reach
from reference_pose.arm_visibility import forearm_inside_torso, torso_faces, torso_ray_depths
from reference_pose.automatic_support import runs
from reference_pose.contact import mix_rotation, two_bone
from reference_pose.grip import set_world, world_fk
from reference_pose.limb_correspondence import follow_pair
from reference_pose.limb_depth import project
from reference_pose.solved_geometry import check_solved_geometry


CHAINS = {
    'legs': (((68,69,70),(73,74,75)), ((13,14),(15,16)), ((11,12),(13,14))),
    'arms': (((13,14,15),(41,42,43)), ((7,8),(9,10)), ((7,8),(62,41))),
}


def tracked_limbs(primary, scores, independent, kind, scale, fps):
    _, primary_ids, independent_ids = CHAINS[kind]
    targets, trust = [], []
    roots = primary[:,[5,6] if kind=='arms' else [11,12]]
    for ids, alt_ids in zip(primary_ids, independent_ids):
        confidence = np.clip((scores[:,ids]-1.7)/2.3,0,1)*.85
        data = np.dstack((primary[:,ids],confidence))
        path, quality, agreed = follow_pair(data, independent[:,alt_ids], scale, fps,roots,
                                           2.9 if kind=='arms' else .34)
        visible = (agreed & (quality>.51)) | (quality>.78)
        # Fill only short interior gaps with observations on both sides.
        for side in range(2):
            good = np.flatnonzero(visible[:,side])
            if len(good)<2:
                continue
            trajectory = PchipInterpolator(good,path[good,side],axis=0)
            for start,stop in runs(~visible[:,side]):
                if start>0 and stop<len(path) and stop-start<=max(1,round(fps*.10)):
                    path[start:stop,side] = trajectory(np.arange(start,stop))
                    quality[start:stop,side] = .54
                    visible[start:stop,side] = True
        targets.append(path)
        trust.append(visible*np.clip(quality,.52,1.))
    xy, confidence = np.stack(targets,axis=2),np.stack(trust,axis=2)
    if kind=='arms':
        # A wrist may emerge outside the body between two samples. Prefer
        # this observed endpoint if two models see the same elbow on its
        # anatomical side and the wrist itself, even under different labels.
        for side in range(2):
            seen = primary[:,9+side]
            other = independent[:,[62,41][1-side]]
            elbow = independent[:,7+side]
            bounds = roots[:,:,0]
            outside = ((seen[:,0]<bounds.min(1)-.12*scale) | (seen[:,0]>bounds.max(1)+.12*scale))
            confirmed = (outside & (other[:,2]>.66) & (elbow[:,2]>.50)
                         & (np.linalg.norm(seen-other[:,:2],axis=1)<.09*scale)
                         & (np.linalg.norm(primary[:,7+side]-elbow[:,:2],axis=1)<.12*scale)
                         & (np.linalg.norm(seen-xy[:,side,1],axis=1)>.32*scale))
            for start,stop in runs(confirmed):
                if stop-start<2:
                    continue
                xy[start:stop,1-side,1] = xy[start:stop,side,1]
                confidence[start:stop,1-side,1] = .52
                xy[start:stop,side,1] = .65*seen[start:stop]+.35*other[start:stop,:2]
                confidence[start:stop,side,1] = .93
    return xy, confidence


def grounded_shift(shift, wrists, up, plane):
    """Keep the floor height of a weight-bearing arm during a depth repair.

    Moving a crouching body along a camera ray includes a vertical component.
    Near full reach the arm cannot undo this motion by straightening. Transfer
    just the component parallel to the floor, then solve both knees from the
    corrected hips. Ease in as the nearest hand comes down to the floor.
    """
    height = (wrists @ up - plane).min(1)
    amount = np.clip((.245-height)/.100,0.,1.)
    amount = amount*amount*(3.-2.*amount)
    return shift-((shift @ up)*amount)[:,None]*up


def terminal_stance(world, mesh, soles, up, plane, witness, focal, center, scale, fps):
    """Attach two distinct stationary footprints to one reachable pelvis."""
    count = len(witness)
    duration = min(count,max(7,round(.34*fps)))
    ankles = world[..., :3,3][:,[70,75]].astype(float)
    clear = np.stack([(mesh[:,sole]@up-plane).min(1) for sole in soles],axis=1)
    path = witness[:,[13,14],:2]
    anchor = np.median(path[-duration:],axis=0)
    if np.linalg.norm(anchor[0]-anchor[1])<.30*scale:
        return
    stationary = (np.linalg.norm(path-anchor,axis=2)<max(5.,.085*scale))
    stationary &= witness[:,[13,14],2]>.62
    full = next(((a,b) for a,b in runs(stationary.all(1)) if b==count and b-a>=duration),None)
    if full is None:
        return
    first,_ = full
    error = np.linalg.norm(project(ankles,focal,center)-path,axis=2)
    mismatch = error[first:].max(1)>max(13.,.22*scale)
    if mismatch.sum()<4 or np.median(clear[first:],axis=0).max()>.045:
        return
    # Require a reliable incoming two-foot pose near the surface. The rays
    # may graze the floor, so use the incoming 3D stance to constrain depth.
    aligned = (error<max(8.,.125*scale)).all(1) & (abs(clear)<.019).all(1)
    incoming = np.flatnonzero(aligned & stationary.all(1) & (np.arange(count)<first+duration))
    if not len(incoming):
        return
    donor = int(incoming[0])
    ids = np.arange(max(1,donor-1),count)
    gain = np.clip((ids-ids[0]+1)/max(4.,.17*fps),0.,1.)
    rays = np.column_stack(((anchor-center)/focal,np.ones(2)))
    held = rays*ankles[donor,:,2,None]
    held += ((ankles[donor]-held)@up-clear[donor]+.004)[:,None]*up
    end = ankles[ids]+(held-ankles[ids])*gain[:,None,None]
    root = world[ids,1,:3,3]
    depth = (world[donor,1,2,3]-root[:,2])*gain
    shift = root/root[:,2,None]*depth[:,None]
    shift = grounded_shift(shift,world[ids,...,:3,3][:,[15,43]],up,plane)
    hips = world[ids,...,:3,3][:,[68,73]].astype(float)
    knees = world[ids,...,:3,3][:,[69,74]].astype(float)
    lengths = np.stack((np.linalg.norm(knees-hips,axis=2),np.linalg.norm(ankles[ids]-knees,axis=2)),axis=2)
    knee_pixels = witness[ids][:,[11,12],:2]
    knee_rays = np.concatenate(((knee_pixels-center)/focal,np.ones((*knee_pixels.shape[:2],1))),axis=2)
    knee_depth = world[donor,[69,74],2,3]
    hint = knee_rays*knee_depth[None,:,None]
    mid, span = knees_for_fixed_feet((hips+shift[:,None]).reshape(-1,3),hint.reshape(-1,3),
                                    end.reshape(-1,3),lengths.reshape(-1,2))
    if np.any(span>lengths.sum(2).ravel()-.001):
        return
    return ids,donor,gain,dict(shift=shift,ankle=end,knee=mid.reshape(-1,2,3))


def refine(folder, evidence):
    report = {'applied': [], 'rejected': []}
    meta = read(folder/'manifest.json')
    if (read(folder/'camera_motion_report.json').get('status')!='stationary'
            or any((folder/f).is_file() for f in ('pan_camera.npz','floor_camera.npz'))):
        return report
    params = archive(folder/'final_parameters.npz')
    if params.get('limb_correspondence_verified'):
        return report
    rows = read(folder/'observations.json')
    alternate = archive(evidence)
    frames = params['source_frames']
    if (len(frames)<8 or not np.array_equal(frames,alternate['source_frames'])
            or not np.array_equal(frames,[r['frame'] for r in rows])):
        return report
    native = archive(folder/'native_cache.npz')
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    check_solved_geometry(params,shape,motion,accept_legacy_root=True)
    support = archive(folder/'support.npz')
    world, mesh = motion['transforms'], shape['vertices_camera']
    state = support['state']
    focal, center, fps = meta['focal_px'],np.asarray(meta['image_size'])/2,meta['fps']
    up, plane = support['ground_normal'],support['ground_offset']
    xy = np.asarray([r['xy'] for r in rows])
    scores = np.asarray([r['scores'] for r in rows])
    scale = max(27., float(np.median(np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1),axis=1))))
    identity = np.broadcast_to(np.eye(3),(len(frames),3,3))
    soles = [support['sole_left'],support['sole_right']]
    runtime = None
    faces = None
    new_support = False

    def decode(ids, posed, translation):
        nonlocal runtime
        if runtime is None:
            sys.path.insert(0,str(ENGINE))
            from reference_pose.native_surface import decoder
            runtime = decoder(ENGINE,params,native)
        from reference_pose.native_surface import surface
        return surface(runtime,posed,translation)

    def settle_torso():
        shoulder_marks = alternate['xyc'][:,[5,6]]
        target = .70*shoulder_marks[...,:2]+.30*xy[:,[5,6]]
        separation = np.linalg.norm(shoulder_marks[...,:2]-xy[:,[5,6]],axis=2).max(1)
        joints = world[..., :3,3]
        hips = project(joints[:,[68,73]],focal,center).mean(1)
        old = project(joints[:,[13,41]],focal,center)
        error = np.linalg.norm(old-target,axis=2).mean(1)
        torso = joints[:,4]-joints[:,1]
        supported_hand = (joints[:,[15,43]]@up-plane<.20).any(1)
        valid = ((shoulder_marks[...,2].min(1)>.77) & (separation<max(5.,.09*scale))
                 & (torso@up>.70*np.linalg.norm(torso,axis=1)) & ~supported_hand
                 & (np.linalg.norm(target[:,0]-target[:,1],axis=1)>.24*scale)
                 & (error>max(5.,.065*scale)))
        if valid.sum()<3:
            return
        turns = fit_shoulder_line(world,world,target-hips[:,None],valid,focal,center,fps,
                                  pivot_joint=2,centroid_weight=2.6)
        ids = np.flatnonzero((np.linalg.norm(turns,axis=1)>.008)&~supported_hand)
        if len(ids)<3:
            return
        q = params['poses'][ids].copy()
        for k,i in enumerate(ids):
            t = params['translation'][i]
            for strength in (1.,.68,.40,.20):
                candidate = params['poses'][i].copy()
                chest = Rotation.from_rotvec(turns[i]*strength).as_matrix()@world[i,2,:3,:3]
                set_world(candidate,world[i],2,chest,native)
                restore_arms(candidate,t,native,world[i])
                now = world_fk(candidate,t,native)
                drift = np.linalg.norm(now[[15,43],:3,3]-joints[i,[15,43]],axis=1).max()
                if drift<.011:
                    set_world(candidate,now,7,world[i,7,:3,:3],native)
                    q[k] = candidate
                    break
        v,j,w = decode(ids,q,params['translation'][ids])
        points = w[..., :3,3]
        shoulder_error = np.linalg.norm(project(points[:,[13,41]],focal,center)-target[ids],axis=2).mean(1)
        line = target[ids,0]-target[ids,1]
        before_line = np.linalg.norm(old[ids,0]-old[ids,1]-line,axis=1)
        new_xy = project(points[:,[13,41]],focal,center)
        after_line = np.linalg.norm(new_xy[:,0]-new_xy[:,1]-line,axis=1)
        used = valid[ids]
        wrists = np.linalg.norm(points[:,[15,43]]-joints[ids][:,[15,43]],axis=2).max()
        sole_shift = max(np.linalg.norm(v[:,sole]-mesh[ids][:,sole],axis=2).max() for sole in soles)
        if (shoulder_error[used].mean()>.92*error[ids][used].mean()
                or after_line[used].mean()>.90*before_line[used].mean()
                or wrists>.014 or sole_shift>.001):
            report['rejected'].append(dict(kind='torso',frames=frames[ids[used]].tolist(),
                                           error_px=[float(error[ids][used].mean()),float(shoulder_error[used].mean())],
                                           shoulder_line_px=[float(a[used].mean()) for a in (before_line,after_line)],
                                           wrist_shift_mm=float(wrists*1000),reason='body_projection_or_reach'))
            return
        mesh[ids],shape['joints_camera'][ids],world[ids],params['poses'][ids] = v,j,w,q
        report['applied'].append(dict(kind='torso',frames=frames[ids[used]].tolist(),
                                     error_px=[float(error[ids][used].mean()),float(shoulder_error[used].mean())]))

    def evaluate(ids, posed, chain, kind, side, target, dependable, core, guard=True):
        nonlocal faces
        base = world[ids,...,:3,3][:,chain].copy()
        vertices, joints, transforms = decode(ids,posed,params['translation'][ids])
        fitted = transforms[..., :3,3][:,chain]
        original = np.linalg.norm(project(base[:,1:],focal,center)-target,axis=-1)
        current = np.linalg.norm(project(fitted[:,1:],focal,center)-target,axis=-1)
        data = dependable[ids]>.50
        old_error, new_error = [(error[core]*data[core]).sum()/max(1,data[core].sum())
                                for error in (original,current)]
        old_gap, new_gap = [np.stack([(v[:,inds]@up-plane).min(1) for inds in soles],axis=1)
                            for v in (mesh[ids],vertices)]
        peak = [float(np.linalg.norm(np.diff(p[:,1:]-p[:,:1],n=2,axis=0),axis=2).max(initial=0.)*1000)
                for p in (base,fitted)]
        triplet = data[:-2] & data[1:-1] & data[2:]
        observed_peak = [float(np.linalg.norm(np.diff(project(p[:,1:],focal,center)-target,n=2,axis=0),
                                              axis=2)[triplet].max(initial=0.)) for p in (base,fitted)]
        event = dict(kind=kind,side=('left','right')[side],frames=frames[ids[core]].tolist(),
                     error_px=[float(old_error),float(new_error)],peak_mm=peak,
                     screen_acceleration_error_px=observed_peak)
        depth_peak = [np.abs(np.diff(p[:,1:,2]-p[:,:1,2],n=2,axis=0)).max(initial=0.) for p in (base,fitted)]
        event['depth_acceleration_mm'] = [float(a*1000) for a in depth_peak]
        explained = observed_peak[1] < .98*observed_peak[0] and depth_peak[1]<max(.15,1.12*depth_peak[0])
        if new_error > .84*old_error or (peak[1]>max(105.,peak[0]*1.26) and not explained):
            report['rejected'].append(dict(event, reason='projection_or_trajectory'))
            return
        if np.min(new_gap-np.minimum(old_gap,0.))<-.008:
            report['rejected'].append(dict(event,reason='floor',lowest_mm=float(new_gap.min()*1000)))
            return
        if kind=='arms':
            if faces is None:
                faces = torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],
                                    read(folder/'skin_joint_names.json'))
            old_inside = forearm_inside_torso(world[ids],mesh[ids],faces,focal)
            new_inside = forearm_inside_torso(transforms,vertices,faces,focal)
            blocked = (new_inside & ~old_inside).reshape(len(ids),-1).any(1)
            if blocked.any():
                report['rejected'].append(dict(event,reason='arm_crosses_torso',
                                               collision_frames=frames[ids[blocked]].tolist()))
                if guard:
                    base_q = params['poses'][ids]
                    relative = posed @ base_q.transpose(0,1,3,2)
                    rotvec = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(*base_q.shape[:2],3)
                    distance = np.min(abs(ids[:,None]-ids[blocked]),axis=1)
                    ease = np.clip(distance/2.,0.,1.)
                    active = core & (ease>.4)
                    if active.sum()>=2 and (original[active]*data[active]).max(initial=0.)>max(15.,.23*scale):
                        rotating = Rotation.from_rotvec((rotvec*ease[:,None,None]).reshape(-1,3)).as_matrix()
                        candidate = rotating.reshape(base_q.shape).astype(base_q.dtype)@base_q
                        return evaluate(ids,candidate,chain,kind,side,target,dependable,active,guard=False)
                return
        mesh[ids],shape['joints_camera'][ids],world[ids],params['poses'][ids] = vertices,joints,transforms,posed
        report['applied'].append(event)
        return True

    contact = terminal_stance(world,mesh,soles,up,plane,alternate['xyc'],focal,center,scale,fps)
    if contact is not None:
        ids,donor,gain,fit = contact
        q,t = apply_reach(dict(poses=params['poses'][ids],translation=params['translation'][ids]),
                          native,world[ids],fit)
        for i,frame in enumerate(ids):
            for bone in (70,71,75,76):
                actual = world_fk(q[i],t[i],native)
                orientation = mix_rotation(world[frame,bone,:3,:3],world[donor,bone,:3,:3],gain[i])
                set_world(q[i],actual,bone,orientation,native)
            actual = world_fk(q[i],t[i],native)
            for upper,lower,wrist in CHAINS['arms'][0]:
                a,b,c = actual[[upper,lower,wrist],:3,3]
                gap = world[frame,wrist,:3,3]@up-plane
                release = np.clip((.14-gap)/.060,0.,1.)
                if release<=0.:
                    continue
                target = c-up*((fit['shift'][i]@up)*release)
                r0,r1,_,_,_ = two_bone(a,b,c,target,actual[upper,:3,:3],actual[lower,:3,:3])
                set_world(q[i],actual,upper,r0,native)
                set_world(q[i],world_fk(q[i],t[i],native),lower,r1,native)
                set_world(q[i],world_fk(q[i],t[i],native),wrist,actual[wrist,:3,:3],native)
        vertices,joints,transforms = decode(ids,q,t)
        core = gain>=1.
        gaps = np.stack([(vertices[:,sole]@up-plane).min(1) for sole in soles],axis=1)
        foot_target = alternate['xyc'][ids][:,[13,14],:2]
        images = [project(w[..., :3,3][:,[70,75]],focal,center) for w in (world[ids],transforms)]
        errors = [float(np.linalg.norm(image[core]-foot_target[core],axis=2).mean()) for image in images]
        wrists = world[ids,...,:3,3][:,[15,43]]
        new_wrists = transforms[..., :3,3][:,[15,43]]
        near_floor = wrists@up-plane < .085
        wrist_height_shift = abs((new_wrists-wrists)@up)[near_floor].max(initial=0.)
        event = dict(kind='stance',frames=frames[ids[core]].tolist(),error_px=errors,
                     floor_gap_mm=(gaps[core].max(0)*1000).tolist(),
                     palm_height_change_mm=float(wrist_height_shift*1000))
        if gaps.min()>=-.010 and gaps[core].max()<=.012 and errors[1]<.65*errors[0] and wrist_height_shift<.027:
            mesh[ids],shape['joints_camera'][ids],world[ids],params['poses'][ids],params['translation'][ids] = (
                vertices,joints,transforms,q,t)
            held = ids[core]
            toe_gaps = np.stack([(vertices[:,support['toe_'+tag]]@up-plane).min(1)
                                 for tag in ('left','right')],axis=1)
            foot_axis = transforms[core,...,:3,3][:,[71,76]]-transforms[core,...,:3,3][:,[70,75]]
            toes = (toe_gaps[core]<.010) & (foot_axis@up < -.065)
            state[held] = np.where(toes,1,3)
            support['contact'][held] = True
            support['targets'][held] = transforms[core,...,:3,3][:,[70,75]]
            if 'targets_final' in support:
                support['targets_final'][held] = support['targets'][held]
            support['floor_constrained'][held] = True
            support['height_constrained'][held] = True
            support['foot_rot'][held] = transforms[core][:,[70,75],:3,:3]
            support['toe_rot'][held] = transforms[core][:,[71,76],:3,:3]
            new_support = True
            report['applied'].append(event)
        else:
            report['rejected'].append(dict(event,reason='stance_surface'))

    settle_torso()
    for kind, (chains, _, _) in CHAINS.items():
        target, trust = tracked_limbs(xy,scores,alternate['xyc'],kind,scale,fps)
        for side,chain in enumerate(chains):
            source, confidence = target[:,side],trust[:,side]
            fixed = (state[:,side]>0) if kind=='legs' else (
                world[:,chain[-1],:3,3]@up-plane < .20)
            base = project(world[..., :3,3][:,chain[1:]],focal,center)
            delta = np.linalg.norm(base-source,axis=-1)
            needs = ((delta>max(7. if kind=='legs' else 11.,(.09 if kind=='legs' else .125)*scale))
                     & (confidence>.51)).any(1)
            if kind=='legs':
                fixed |= (mesh[:,soles[side]]@up-plane).min(1)<.027
                # Overlap corrupts a knee even if the ankle was already planted.
                knee_only = fixed & (confidence[:,0]>.68)&(delta[:,0]>max(7.,.074*scale))
                desired = world[..., :3,3][:,chain].copy()
                use = np.flatnonzero(knee_only)
                if len(use)>=2:
                    ray = np.column_stack(((source[use,0]-center)/focal,np.ones(len(use))))
                    knee = ray*desired[use,1,2,None]
                    length = np.linalg.norm(np.diff(desired[use],axis=1),axis=2)
                    mid,_ = knees_for_fixed_feet(desired[use,0],knee,desired[use,2],length)
                    desired[use,1] = mid
                    for start, stop in runs(knee_only):
                        if stop-start<2:
                            continue
                        ids = np.arange(start,stop)
                        q = world_rotations(params['poses'][ids],params['translation'][ids],native,
                                            world[ids],chain,desired[ids],True)
                        evaluate(ids,q,chain,kind,side,source[ids],confidence,np.ones(len(ids),bool))
                needs &= ~fixed
                visible_knee = (confidence[:,0]>.90)&(delta[:,0]>max(7.,.06*scale))
                needs |= visible_knee&~fixed
            else:
                needs &= ~fixed
            # Fit whole connected windows rather than editing the flagged
            # samples in isolation. Adjacent accepted poses are hard anchors.
            padded = np.convolve(needs.astype(int),np.ones(5,dtype=int),'same')>0
            for start,stop in runs(padded & ~fixed):
                ids = np.arange(start,stop)
                core = needs[ids]
                if len(ids)<5 or core.sum()<2:
                    continue
                weight = np.where(confidence[ids]>.5,confidence[ids]*2.6,.32)
                aim = np.where((confidence[ids]>.5)[...,None],source[ids],base[ids])
                for j in (0,-1):
                    if not core[j]:
                        aim[j],weight[j] = base[ids[j]],16.
                scratch = dict(params,poses=params['poses'].copy())
                first,last = np.flatnonzero(core)[[0,-1]]
                constraint = None
                if kind=='legs':
                    gap = (mesh[ids][:,soles[side]]@up-plane).min(1)
                    constraint = up,np.maximum(0.,gap-.004)
                fit_chain(scratch,native,world,chain,ids,identity,focal,center,aim,weight,
                          slice(first,last+1),depth_continuity=True,floor_constraint=constraint)
                if kind=='legs':
                    # A point-track change should not invent a toe roll.
                    for frame in ids:
                        q = scratch['poses'][frame]
                        current = world_fk(q,params['translation'][frame],native)
                        set_world(q,current,chain[2],world[frame,chain[2],:3,:3],native)
                if evaluate(ids,scratch['poses'][ids],chain,kind,side,source[ids],confidence,core):
                    continue
                if kind!='arms' or report['rejected'][-1]['reason']!='arm_crosses_torso':
                    continue
                # Reappearance can constrain the wrist while the forearm
                # is still behind the torso. Test each free side of the skin.
                fractions = np.linspace(0.,1.,5)
                lines = aim[:,0,None]*(1.-fractions[:,None])+aim[:,1,None]*fractions[:,None]
                depth = world[ids,chain[1],2,3,None,None]
                rays = np.concatenate(((lines-center)*depth/focal,
                                       np.broadcast_to(depth,(*lines.shape[:2],1))),axis=-1)
                near,far = torso_ray_depths(rays,mesh[ids],faces,focal)
                front,back = np.median(near,axis=-1),np.median(far,axis=-1)
                behind = np.median(world[ids,chain[1],2,3]-world[ids,4,2,3])>=0
                sides = [(back+.037,-1),(front-.037,1)]
                if not behind:
                    sides.reverse()
                for boundary,sign in sides:
                    boundary = np.where(np.isfinite(boundary),boundary,sign*100.)
                    scratch = dict(params,poses=params['poses'].copy())
                    fit_chain(scratch,native,world,chain,ids,identity,focal,center,aim,weight,
                              slice(first,last+1),(fractions,boundary,sign),depth_continuity=True)
                    if evaluate(ids,scratch['poses'][ids],chain,kind,side,source[ids],confidence,core):
                        break
    if report['applied']:
        from reference_pose.native_surface import save_result
        params['limb_correspondence_verified'] = np.array(True)
        save_result(folder,params,shape,motion)
    if new_support:
        path = folder/'support.correspondence.npz'
        np.savez_compressed(path,**support)
        path.replace(folder/'support.npz')
    return report


if __name__ == '__main__':
    folder,evidence = map(Path,sys.argv[1:])
    (folder/'limb_correspondence_report.json').write_text(
        json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
