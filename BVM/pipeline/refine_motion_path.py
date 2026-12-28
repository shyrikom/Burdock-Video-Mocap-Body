"""Solve complete body trajectories on the native SOMA hierarchy after landmark fitting."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_continuity import observations
from pipeline.refine_limb_correspondence import tracked_limbs
from pipeline.refine_limb_depth import archive, read
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.limb_depth import project
from reference_pose.motion_path import Path as RotationPath, log_rotation, transpose
from reference_pose.path_support import bridge_missing, false_palm_contacts, isolated_heel_change, paired_landing_shift
from reference_pose.path_support import lift_free_sole
from reference_pose.path_hand import hand_vertices, open_intervals
from reference_pose.path_extension import align_hips, extension_evidence, extension_terms
from reference_pose.path_digits import palm_rays, palm_terms, soften_digits
from reference_pose.path_stance import broken_plants, apply_plants
from reference_pose.path_depth import projected_pivot, rebuild_pivot, landing_flexion
from reference_pose.path_reach import arm_reach_terms, inverted_press, shoulder_reach
from reference_pose.path_flight import airborne_arch, independent_lifts
from reference_pose import flight_phase
from reference_pose.path_flight import flight_crossings, prepare_crossings, crossing_terms
from reference_pose.path_kneel import knee_hold, edge_support
from reference_pose.folded_stance import at_cut
from reference_pose.repeated_swing import repeated_swing,seed_repeated_swing,check_swing
from reference_pose.path_wrists import separate_wrists
from reference_pose.path_roll import ease_rolls
from reference_pose.path_constraints import angle_terms, point_terms, hinge, indexed, segment_clearance, ground_clearance
from reference_pose.path_constraints import pivot_terms, knee_height, landing_depth
from reference_pose.path_acceptance import planted_drift, reject_reasons, validate_frames, visible_errors

LEGS = ((68,69,70),(73,74,75))
TORSO = ((2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(4,12),(4,40),(12,13),(40,41))


def align_image(points, target, trust, focal, center, recover_wrist=False):
    """A visible track pins phase. A doubtful, single-frame sample cannot pin depth."""
    desired = points.copy()
    confidence = np.ones(points.shape[:2])
    if target is None:
        return desired,confidence
    old = project(points[:,:2],focal,center)
    step = (target-old)*points[:,:2,2:]/focal
    distance = np.linalg.norm(step,axis=2)
    agreed = np.clip((trust-.55)/.28,0.,1.)*np.clip((.16-distance)/.10,0.,1.)
    # A position reached by an isolated reversal in the observations is
    # especially uncertain if the other detector did not confirm its side.
    rotation = np.diff(target, n=2, axis=0)*points[1:-1,:2,2:]/focal
    reversal = np.linalg.norm(rotation,axis=2)
    agreed[1:-1] *= np.clip((.38-reversal)/.20,.18,1.)
    if recover_wrist:
        # After a separation the old reconstruction can still follow the
        # other hand. A consistent multi-frame measurement must be allowed
        # to leave that basin, even if it is far from the current wrist.
        seen = trust[:,1]>.80
        step_size = np.linalg.norm(np.diff(target[:,1],axis=0),axis=1)*points[1:,1,2]/focal
        linked = (step_size<.155)&seen[:-1]&seen[1:]
        good = linked[1:]&linked[:-1]&(reversal[:,1]<.070)
        valid = np.zeros(len(points),bool)
        valid[1:-1] = good
        valid[:-2] |= good
        valid[2:] |= good
        boost = valid*np.clip((.41-distance[:,1])/.11,0.,1.)
        agreed[:,1] = np.maximum(agreed[:,1],boost)
    desired[:,:2,:2] += step*agreed[...,None]*np.where(trust>.95,.83,.53)[...,None]
    confidence[:,:2] = .76 + .57*agreed
    if recover_wrist:
        desired[:,1,:2] += .33*step[:,1]*boost[:,None]*(trust[:,1,None]<=.95)
        confidence[:,1] += .10*boost
    return desired,confidence


def fit_pelvis(world, native, poses, fps, hold, supported, adjust):
    path = RotationPath(world,native,[(1,2),(1,68),(1,73)],fps)
    path.start += adjust
    path.target += adjust[:,None]
    r = path.initial
    angular = log_rotation(r[1:]@transpose(r[:-1]))
    if np.max(np.linalg.norm(np.diff(angular,axis=0),axis=-1)) < np.deg2rad(7.)*path.rate**2:
        return path.target,r[:,0]
    path.fixed[hold] = True
    x = world[...,:3,3]
    ankles = x[:,[70,75]]
    reach = (np.linalg.norm(np.diff(x[:,[LEGS[0],LEGS[1]]],axis=2),axis=-1).sum(2))
    # Keep the original extension margin, up to a few millimetres.
    margin = reach-np.linalg.norm(x[:,[68,73]]-ankles,axis=2)
    path.fixed[(supported & (margin<.003)).any(1)] = True
    def assemble(eq, r):
        angle_terms(eq,path,r,[5.8],[2.8],[1.7],.60)
        pos,_ = point_terms(eq,path,r,path.target,[[.016,.018,.02]]*3,[.018]*3,[.011]*3,x[:,1])
        invalid = np.linalg.norm(pos[:,1:]-ankles,axis=2) > reach-.002
        for side in range(2):
            mask = invalid[:,side]&supported[:,side]
            if mask.any():
                from reference_pose.motion_path import blocks
                radial = pos[mask,side+1]-ankles[mask,side]
                dist = np.linalg.norm(radial,axis=-1)
                along = blocks((radial/dist[:,None])[:,None])
                jac = along@indexed(path,path.point_jacobian(r),side+1,mask)
                eq.add(dist-reach[mask,side]+.002,jac,.0002)
    r = path.solve(assemble,steps=8)
    targets = path.positions(r)
    beyond = np.linalg.norm(targets[:,1:]-ankles,axis=2)>reach
    r[(beyond&supported).any(1)] = path.initial[(beyond&supported).any(1)]
    path.assign(poses,r)
    return path.positions(r),r[:,0]


def compensate_projection(points, shift):
    """Pre-compensate a pending global translation in the camera plane."""
    rays = points[...,:2]/np.maximum(.1,points[...,2:])
    return rays*shift[:,None,2:]-shift[:,None,:2]


def fit_torso(world, native, poses, fps, hold, pelvis, root, shift, arch, patches, press):
    path = RotationPath(world,native,TORSO,fps)
    path.start = pelvis[:,0]
    offset = .60*(path.start-world[:,2,:3,3])[:,None]
    active = np.clip(np.abs(shift[:,2])/.15,0.,1.)[:,None,None]
    path.target[...,:2] += (offset[...,:2]*(1.-active)
                            +compensate_projection(path.target,shift)*active)
    path.target[...,2:] += offset[...,2:]
    if arch.any():
        # Move the lumbar end of the spine with the pelvis, preserving
        # the visible head, shoulder and wrist rays during the arc.
        portion = np.array([.96,.77,.27,.12,0.,-.06,.65,.65,.24,.24])
        path.target += (portion-.60)[None,:,None]*arch[:,None]
    path.frame[:,0] = root
    path.fixed[hold] = True
    origin = world[:,1,:3,3]
    contact = []
    for side,(_,hard,goal,_,_) in enumerate(patches):
        use = hard & arch.any(1)
        if not use.any():
            continue
        j = ARM_CHAINS[side]
        arm = world[...,:3,3][:,j]
        length = np.linalg.norm(np.diff(arm,axis=1),axis=2).sum(1)
        planned = arm[:,0]+press
        desired = np.linalg.norm(planned-goal,axis=1)
        contact.append((side,use,goal[use],np.minimum(desired,length-.007)[use],planned[use]))
    def assemble(eq, r):
        angle_terms(eq,path,r,[4,4,6,5,5,8,8,8],
                    [2.6,2.7,3,3,3,4,4,4],[1.6,1.8,2,2,2,2.6,2.5,2.5],.75)
        points,jac = point_terms(eq,path,r,path.target,
                    [[x,x,x*2.] for x in (.01,.012,.014,.015,.018,.025,.014,.014,.018,.018)],
                    [.022]*10,[.012]*10,origin)
        for side,use,wrist,desired,planned in contact:
            from reference_pose.motion_path import blocks
            shoulder = points[use,8+side]
            branch = indexed(path,jac,8+side,use)
            axis = shoulder-wrist
            d = np.linalg.norm(axis,axis=1)
            radial = blocks((axis/np.maximum(d[:,None],.01))[:,None])
            eq.add(shoulder-planned,branch,[.016,.019,.035])
            eq.add(d-desired,radial@branch,.00065)
    r = path.solve(assemble,steps=18 if contact else 9)
    path.assign(poses,r)
    return path.positions(r)[:,8:],r[:,6:]


def arm_clearance(mesh, faces, blocked):
    lattice = np.indices((3,3,3)).reshape(3,-1).T-1
    axes = lattice[np.any(lattice,axis=1)].astype(float)
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    bounds = np.empty((len(mesh),len(axes)))
    ids = np.unique(faces)
    for a in range(0,len(mesh),32):
        bounds[a:a+32] = (mesh[a:a+32,ids]@axes.T).max(1)
    return axes,bounds,~blocked


def fit_arm(world, native, poses, fps, side, shoulder, parent, target, trust, focal, center,
            hold, hull, missing, patch, xy, scores, image_world, shift, reach, sweeps=()):
    a,b,c = ARM_CHAINS[side]
    path = RotationPath(world,native,[(a,b),(b,c),(c,c+11)],fps)
    path.start = shoulder
    path.frame[:,0] = parent
    mask,hard,goal,rotation,_ = patch
    path.fixed[hold & ~mask] = True
    bridge_missing(path, missing)
    seed_repeated_swing(path,sweeps,side,trust)
    path.initial[mask,2] = rotation[mask]
    path.fixed[hard,2] = True
    palm = palm_rays(path,xy,scores,side,target,trust,mask|hold|missing,focal,fps)
    rays = path.target
    if image_world is not world:
        # Keep already measured wrist/elbow rays after a large camera-depth
        # repair. A translated shoulder is not evidence of a translated hand.
        rays = image_world[...,:3,3][:,[b,c,c+11]].copy()
        rays *= path.target[:,:,2:]/np.maximum(.1,rays[:,:,2:])
    desired,weight = align_image(rays,target,trust,focal,center,recover_wrist=True)
    desired[...,:2] += compensate_projection(desired,shift)
    if palm is not None:
        allowed,_,amount = palm
        along = xy[:,91+21*side]-target[:,1]
        desired[allowed,1,:2] += .42*along[allowed]*amount[allowed,None]*path.target[allowed,1,2:]/focal
    desired[mask,1] = goal[mask]
    path.target[mask,1] = goal[mask]
    weight[mask,:2] = .70
    origin = world[:,1,:3,3]
    def assemble(eq, r):
        local, lj = angle_terms(eq,path,r,[15,18,21],[5.,6.,6.5],[3.2,3.8,4.],.76)
        hinge(eq,path,local,lj,1,(-1,1)[side],False)
        points, jac = point_terms(eq,path,r,desired,
                      [[.024,.024,.069],[.021,.021,.089],[.057,.057,.113]],
                      [.035,.058,.082],[.021,.034,.052],origin,weight)
        if hull is not None:
            segment_clearance(eq,path,points,jac,hull)
        palm_terms(eq,path,points,jac,palm)
        arm_reach_terms(eq,path,points,jac,reach,mask|hold|missing)
        if mask.any():
            landing_depth(eq,path,points,jac,shift,mask)
            tight = np.where(hard[mask],.00055,.009)
            eq.add(points[mask,1]-goal[mask],indexed(path,jac,1,mask),tight[:,None])
    r = path.solve_descent(assemble)
    exact_endpoints(path,r,hard)
    path.assign(poses,r)
    soften_digits(poses,c,mask|hold,fps)
    return 0 if palm is None else int(palm[0].sum())


def exact_endpoints(path, rot, locked):
    """Put the elbow or knee on the two-sphere intersection at its fixed endpoint."""
    if not locked.any():
        return
    p = path.positions(rot)
    hip = path.start[locked]
    leg = path.target[locked,1]-hip
    dist = np.linalg.norm(leg,axis=1,keepdims=True)
    axis = leg/np.maximum(dist,1e-8)
    a,b = np.linalg.norm(path.dirs[locked,:2],axis=2).T[...,None]
    along = (dist**2+a**2-b**2)/(2.*np.maximum(dist,1e-8))
    radius = np.sqrt(np.maximum(0.,a**2-along**2))
    pole = p[locked,0]-hip
    pole -= (pole*axis).sum(1,keepdims=True)*axis
    length = np.linalg.norm(pole,axis=1,keepdims=True)
    new = hip+axis*along+radius*pole/np.maximum(length,1e-8)
    for k,i in enumerate(np.flatnonzero(locked)):
        if length[k,0]<1e-6 or dist[k,0]<1e-6:
            rot[i] = path.initial[i]
            continue
        rot[i,0] = between(p[i,0]-hip[k],new[k]-hip[k])@rot[i,0]
        rot[i,1] = between(p[i,1]-p[i,0],path.target[i,1]-new[k])@rot[i,1]
        rot[i,2] = path.initial[i,2]


def knee_gaps(knee, mesh, up, level):
    gaps = np.ones(len(knee))
    for i in np.flatnonzero(knee@up-level<.22):
        around = np.sum((mesh[i]-knee[i])**2,axis=1)<.14**2
        if around.any():
            gaps[i] = (mesh[i,around]@up).min()-level
    return gaps


def fit_leg(world, native, poses, fps, side, target, trust, focal, center, mesh, support, locked, pelvis, root, extended, plants, transition, seat, knee_bias=None, crossings=(), fold=None, exchanges=()):
    a,b,c = LEGS[side]
    path = RotationPath(world,native,[(a,b),(b,c),(c,c+1)],fps)
    path.start = pelvis[:,1+side]
    path.frame[:,0] = root
    restored = apply_plants(path,poses,c,plants)
    locked = locked | restored
    donor = isolated_heel_change(world,support['state'],side,fps)
    repair = donor>=0
    if repair.any():
        reach = np.linalg.norm(path.dirs[:,:2],axis=2).sum(1)
        repair &= np.linalg.norm(path.target[donor,1]-path.start,axis=1)<reach-.0001
        path.target[repair,1:] = path.target[donor[repair],1:]
        path.initial[repair,2] = path.initial[donor[repair],2]
        poses[repair,c] = poses[donor[repair],c]
    desired, weight = align_image(path.target,target,trust,focal,center)
    origin = world[:,1,:3,3]
    up, level = support['ground_normal'],support['ground_offset']
    skin = mesh[:,support[('sole_left','sole_right')[side]]]
    knee = world[:,b,:3,3]
    k_gap = knee_gaps(knee,mesh,up,level)
    grounded = (k_gap<.012)
    seat_position, seat_lock = seat
    grounded |= seat_lock
    wanted_height = knee@up + .003-k_gap
    if knee_bias is not None:
        wanted_height += knee_bias
    # Do not turn an isolated contact estimate into a hard knee pin.
    for lo,hi in runs(grounded):
        if hi-lo < max(3,round(.10*fps)):
            grounded[lo:hi] = False
    pivot = seat_lock.copy()
    toe_world = world[:,c+1,:3,:3]
    toe_local = (native['orient_parent_t'][c+1].T@transpose(world[:,c,:3,:3])@
                 toe_world@native['orient'][c+1].T)
    toe_angle = np.linalg.norm(log_rotation(toe_local),axis=1)
    for lo,hi in runs(support['state'][:,side]==1):
        # Only flex the hindfoot when a genuine sustained pivot has
        # excessive toe rotation. Ordinary contacts remain immutable.
        if hi-lo>=max(5,round(.20*fps)) and (toe_angle[lo:hi] > np.deg2rad(78.)).sum()>=3:
            pivot[lo:hi] = True
    fixed = locked & ~pivot
    path.fixed[fixed,2] = True
    local = (skin-path.target[:,1,None])@path.initial[:,2]
    gap = (skin@up).min(1)-level
    floor = up,level,local,np.where(transition,.0035,np.clip(gap,.002,.005)),locked
    unavailable = locked | repair | grounded | transition
    phase = flight_phase.trajectory(path,native['transforms'],target,trust,focal,center,fps,
                                    side,exchanges,locked,unavailable,desired,weight)
    events = [event for event in crossings if not unavailable[event[1]].any()]
    prepare_crossings(path,desired,events)
    persistent = None
    def assemble(eq,r,plane=floor):
        joint,lj = angle_terms(eq,path,r,[16,18,13],[5.,5.,5.],[3.1,3.2,3.4],.87)
        hinge(eq,path,joint,lj,0,1,True)
        extension_terms(eq,path,joint,lj,extended)
        points,jac = point_terms(eq,path,r,desired,
                     [[.022,.022,.076],[.022,.022,.075],[.044,.044,.08]],
                     [.030,.053,.069],[.019,.028,.040],origin,weight)
        crossing_terms(eq,path,points,jac,events)
        flight_phase.terms(eq,path,points,jac,joint,lj,phase)
        if fold is not None:
            hint,use = fold
            eq.add(points[use,0]-hint[use,side],indexed(path,jac,0,use),.005)
        if fixed.any():
            eq.add(points[fixed,1]-path.target[fixed,1],indexed(path,jac,1,fixed),.0012)
        if transition.any():
            eq.add(points[transition,1]-path.target[transition,1],indexed(path,jac,1,transition),.009)
        if pivot.any():
            pivot_terms(eq,path,r,points,jac,pivot,toe_world,native)
        if grounded.any():
            knee_height(eq,path,points,jac,up,wanted_height,grounded)
        if seat_lock.any():
            eq.add(points[seat_lock,0]-seat_position[seat_lock],
                   indexed(path,jac,0,seat_lock),.0028)
        ground_clearance(eq,path,r,points,jac,plane,persistent)
    warmup = None
    if phase is not None:
        plane = flight_phase.initial_floor(phase,floor)
        warmup = (7,lambda eq,r: assemble(eq,r,plane))
    rot = path.solve(assemble,steps=18,warmup=warmup)
    # At a steep change of sole angle the closest vertex can alternate.
    # Releasing the inequality after a single feasible iterate lets the very
    # next iterate sink. Keep the problematic samples in the active set.
    cloud = local @ transpose(rot[:,2])
    lowest = (cloud@up).min(1)+path.positions(rot)[:,1]@up-level
    missed = (lowest<-.001) & ~locked
    if missed.any():
        persistent = missed, (cloud@up).argmin(1)
        rot = path.solve(assemble,steps=18,warmup=warmup)
    if pivot.any():
        axis = (rot[:,2]@path.dirs[:,2,:,None])[...,0]
        proposed = path.target[:,2]-axis
        reach = np.linalg.norm(path.dirs[:,:2],axis=2).sum(1)
        feasible = np.linalg.norm(proposed-path.start,axis=1)<reach-.00001
        rot[pivot&~feasible,2] = path.initial[pivot&~feasible,2]
        path.target[pivot&feasible,1] = proposed[pivot&feasible]
        path.initial[pivot,2] = rot[pivot,2]
    exact_endpoints(path,rot,locked)
    path.assign(poses,rot)
    if pivot.any():
        poses[pivot,c] = (native['orient_parent_t'][c+1].T@transpose(rot[pivot,2])
                          @toe_world[pivot]@native['orient'][c+1].T)
    return pivot,grounded,k_gap,repair,restored,path.target[:,1:3]

def sample_evidence(folder, frames, evidence, fps):
    if evidence is None or not evidence.is_file():
        return None,None,None,None
    archive2 = archive(evidence)
    if not np.array_equal(frames,archive2['source_frames']):
        raise ValueError('SOMA motion and independent keypoints use different frames.')
    rows = read(folder/'observations.json')
    if not np.array_equal(frames, [row['frame'] for row in rows]):
        raise ValueError('SOMA motion and image measurements use different frames.')
    primary = np.asarray([r['xy'] for r in rows])
    scores = np.asarray([r['scores'] for r in rows])
    scale = max(25., np.median(np.linalg.norm(primary[:,5:7].mean(1)-primary[:,11:13].mean(1),axis=1)))
    arm = observations(folder,frames,primary,scores,archive2['xyc'],scale,fps)
    arm = separate_wrists(*arm,primary,scores,archive2['xyc'],scale,fps)
    leg = tracked_limbs(primary,scores,archive2['xyc'],'legs',scale,fps)
    return (*arm,*leg)


def continuity(w, chain):
    x = w[...,:3,3][:,chain]
    rot = w[:,chain,:3,:3]
    angular = log_rotation(rot[1:]@transpose(rot[:-1]))
    measure = []
    for seq,n,scale in ((x,3,1000.),(angular,1,180./np.pi)):
        norm = np.linalg.norm(np.diff(seq,n=n,axis=0),axis=-1)*scale
        measure.extend([float(np.sqrt((norm**2).mean())),float(norm.max())])
    return np.round(measure,4).tolist()


def refine(folder, evidence, *, allow_recovery=True, allow_wrists=True):
    params = archive(folder/'final_parameters.npz')
    frames = params['source_frames']
    if params.get('motion_path_verified'):
        return {'status':'already_applied'}
    if len(frames)<7 or evidence is None or not evidence.is_file():
        return {'status':'insufficient_evidence'}
    if (not (folder/'camera_motion_report.json').is_file()
            or read(folder/'camera_motion_report.json').get('status')!='stationary'
            or any((folder/f).is_file() for f in ('pan_camera.npz','floor_camera.npz'))):
        return {'status':'moving_camera'}
    if ((folder/'rolling_evidence.json').is_file()
            and read(folder/'rolling_evidence.json').get('status')!='no_supported_roll'):
        return {'status':'body_support'}
    motion = archive(folder/'solved/transforms.npz')
    shape = archive(folder/'solved/geometry.npz')
    world = motion['transforms'].astype(float)
    baseline = world
    skin = shape['vertices_camera']
    native = archive(folder/'native_cache.npz')
    support = archive(folder/'support.npz')
    validate_frames(frames,native['source_frames'],shape['source_frames'],world,support['state'])
    up, level = support['ground_normal'],support['ground_offset']
    soles = [support['sole_left'],support['sole_right']]
    old_floor = np.column_stack([(skin[:,ids]@up).min(1)-level for ids in soles])
    meta = read(folder/'manifest.json')
    focal,center,fps = meta['focal_px'],np.asarray(meta['image_size'])/2,meta['fps']
    arms,arm_weight,legs,leg_weight = sample_evidence(folder,frames,evidence,fps)
    # A free swing may still be very close to the ground. Do not make a
    # jumping depth estimate an immutable anchor just because it is low.
    feet = world[...,:3,3][:,[70,75]]
    speed = np.linalg.norm(np.diff(feet,axis=0),axis=2)*fps
    quiet = np.maximum(np.vstack((speed[0],speed)),np.vstack((speed,speed[-1]))) < .80
    supported = ((old_floor<.021) & quiet) | (support['state']>0)
    wrists = world[...,:3,3][:,[15,43]]
    gap = wrists@up-level
    missing = false_palm_contacts(wrists,gap,None if arms is None else arms[:,:,1],
                                  None if arm_weight is None else arm_weight[:,:,1],fps,focal,center)
    bearing = (gap<.185) & ~missing
    report = {'source_frames':frames.tolist(),'hand_frames':bearing.sum(0).tolist()}
    report['false_contact'] = np.argwhere(missing).tolist()
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, surface, save_result
    weights = archive(folder/'skinning.npz')['weights']
    labels = read(folder/'skin_joint_names.json')
    faces = torso_faces(np.asarray(read(folder/'topology.json')),weights,labels)
    inside = forearm_inside_torso(world,skin,faces,focal).any(2)
    q = params['poses'].copy()
    runtime = decoder(ENGINE,params,native)
    ids = [hand_vertices(weights,labels,side) for side in range(2)]
    hand_gap = np.column_stack([(skin[:,ix]@up).min(1)-level for ix in ids])
    hold = bearing & (hand_gap < .021)
    shift = paired_landing_shift(world[...,:3,3],support['state'],old_floor,up,fps,hold)
    report['depth_change_mm'] = float(np.abs(shift[:,2]).max()*1000)
    patches = []
    report['hand_support'] = []
    xy = scores = None
    if (folder/'observations.json').is_file():
        rows = read(folder/'observations.json')
        xy = np.asarray([r['xy'] for r in rows])
        scores = np.asarray([r['scores'] for r in rows])
    secondary = archive(evidence)['xyc'] if arms is not None else None
    correction = projected_pivot(world,support,old_floor,xy,scores,secondary,
                                 focal,center,fps,bearing,native=native)
    depth_delta = np.zeros_like(shift)
    transition = np.zeros_like(supported)
    if correction is not None and not shift.any():
        rebuilt = rebuild_pivot(q,world,native,correction,xy,scores,secondary,focal,center,fps=fps)
        if rebuilt is not None:
            depth_delta,feet_new,anchored,active = correction
            q = rebuilt
            skin,_,world = surface(runtime,q,params['translation']+depth_delta)
            world = world.astype(float)
            report['recovered_pivot'] = [np.flatnonzero(track).tolist() for track in anchored.T]
            report['placement_mm'] = float(np.max(np.linalg.norm(depth_delta,axis=1))*1000)
            speed = np.linalg.norm(np.diff(feet_new,axis=0),axis=2)*fps
            quiet = np.maximum(np.vstack((speed[0],speed)),np.vstack((speed,speed[-1]))) < .80
            transition = anchored & (support['state']<=0)
            supported = ((old_floor<.021) & quiet & ~anchored) | (support['state']>0)
    plants = [broken_plants(world,support['state'],side,xy,scores,secondary,focal,fps,old_floor)
              for side in range(2)]
    extended = extension_evidence(world[...,:3,3],xy,scores,secondary,support['state'],focal,fps)
    adjust = align_hips(world[...,:3,3],xy,scores,secondary,extended,supported,bearing,focal,center,fps)
    if shift.any():
        flex = landing_flexion(world[...,:3,3],shift,xy,scores,secondary,up,focal,center,fps,bearing)
        if np.linalg.norm(adjust[flex.any(1)],axis=1).max(initial=0.) < .010:
            adjust += flex
    report['extended_frames'] = (extended>.3).sum(0).tolist()
    reaches = []
    loads = []
    for side in range(2):
        patch = open_intervals(world,q,params['translation']+depth_delta,native,side,skin,ids[side],support,
                               xy,scores,missing[:,side],focal,center,fps,
                               lambda p,t:surface(runtime,p,t),shift=shift)
        mask,hard,goal,rotation,intervals = patch
        report['hand_support'].extend(intervals)
        # For a bent or closed hand preserve its shape. Only correct a
        # small penetration with the surface, never force an open gesture.
        lift = bearing[:,side] & (hand_gap[:,side] < .001) & (hand_gap[:,side] > -.056) & ~mask
        goal[lift] += (.002-hand_gap[lift,side,None])*up
        mask[lift] = True
        hard[lift] = True
        patches.append(patch)
        reach = shoulder_reach(world[...,:3,3],xy,scores,secondary,side,focal,fps)
        reaches.append(reach)
        loads.append(inverted_press(world[...,:3,3],up,supported,bearing,side,patch,reach,fps))
    press = independent_lifts(loads[0]+loads[1], adjust)
    adjust += press
    arch = airborne_arch(world[...,:3,3],xy,scores,secondary,up,focal,center,fps,
                         supported,patches,bearing,adjust)
    arch = independent_lifts(arch, adjust-press, shift)
    adjust += arch
    report['arch_mm'] = float(np.linalg.norm(arch,axis=1).max()*1000)
    knee_report = folder/'knee_floor_report.json'
    observations_knee = read(knee_report) if knee_report.is_file() else {}
    proposals = list(observations_knee.get('applied',[]))
    proposals.extend(item for item in observations_knee.get('rejected',[])
                     if item.get('reason')=='surface_or_pose_guard')
    unavailable = (bearing.any(1) | shift.any(1) | transition.any(1)
                   | (np.linalg.norm(adjust,axis=1)>.00025))
    gaps = np.column_stack([knee_gaps(world[:,j,:3,3],skin,up,level) for j in (69,74)])
    fold = None
    if allow_recovery:
        correction,hint,used = at_cut(world[...,:3,3],xy,scores,secondary,up,level,gaps,
                                     support['state'],unavailable,focal,center,fps)
        if used.any():
            adjust += correction
            unavailable |= used
            fold = hint,used
            report['folded_stance'] = np.flatnonzero(used).tolist()
    cropped = []
    if allow_recovery and not bearing.any() and not arch.any() and up[1]<-.8:
        cropped = edge_support(frames,support['state'],gaps,unavailable,fps)
        proposals.extend(cropped)
    settle,positions,seated = knee_hold(world[...,:3,3],frames,xy,scores,secondary,support['state'],
                                      up,level,gaps,proposals,unavailable,focal,center,fps)
    adjust += settle
    seats = [(positions[:,side],seated[:,side]) for side in range(2)]
    report['knee_locks'] = [dict(side='lr'[i],start=int(lo),end=int(hi-1))
                            for i in range(2) for lo,hi in runs(seated[:,i])]
    report['arm_reach_frames'] = [int((reach[0]>.35).sum()) for reach in reaches]
    report['pelvis_mm'] = float(np.linalg.norm(adjust,axis=1).max()*1000)
    pelvis,root = fit_pelvis(world,native,q,fps,bearing.any(1),supported,adjust)
    torso_held = bearing.any(1) & ~arch.any(1)
    shoulder,parent = fit_torso(world,native,q,fps,torso_held,pelvis,root,shift,arch,patches,press)
    feet_info = []
    crossings = [[],[]]
    report['flight_crossings'] = []
    if arch.any() and xy is not None and secondary is not None:
        for side,chain in enumerate(LEGS):
            markers = np.arange(11,16,2)+side
            free = (arch.any(1) & ~supported[:,side] & ~seated[:,side]
                    & ~transition[:,side] & (gaps[:,side]>.012))
            crossings[side] = flight_crossings(world[...,:3,3][:,chain],xy[:,markers],scores[:,markers],
                                              secondary[:,markers-2],focal,fps,free)
            for k,span,*_ in crossings[side]:
                report['flight_crossings'].append(dict(side='lr'[side],bone=('thigh','shin')[k],
                                                       start=int(span.start),end=int(span.stop-1)))
    exchanges = []
    if allow_recovery and legs is not None and world is baseline and not arch.any():
        exchanges = flight_phase.exchange(world,native['transforms'],support['state'],
                                          unavailable|seated.any(1),fps)
    report['exchange_candidates'] = [dict(start=lo,end=hi-1) for lo,hi in exchanges]
    report['palm_directions'] = []
    sweeps = []
    if allow_recovery and world is baseline:
        blocked = unavailable | seated.any(1) | np.logical_or.reduce([p[0] for p in patches])
        sweeps = repeated_swing(world[...,:3,3],arms,arm_weight,skin,faces,blocked,focal,center,fps)
        if sweeps:
            report['rear_swing'] = sweeps
    for side in range(2):
        a,aw,l,lw = [item[:,side] if item is not None else None
                     for item in (arms,arm_weight,legs,leg_weight)]
        rays = fit_arm(world,native,q,fps,side,shoulder[:,side],parent[:,side],a,aw,focal,center,
                bearing[:,side],arm_clearance(skin,faces,inside[:,side]),missing[:,side],
                patches[side],xy,scores,baseline,shift,reaches[side],sweeps)
        report['palm_directions'].append(rays)
        feet_info.append(fit_leg(world,native,q,fps,side,l,lw,focal,center,skin,support,supported[:,side],pelvis,root,extended[:,side],plants[side],transition[:,side],seats[side],crossings=crossings[side],fold=fold,exchanges=exchanges))
    translation = params['translation']+shift+adjust+depth_delta
    v,j,w = surface(runtime,q,translation)
    report['pivot_frames'] = [int(info[0].sum()) for info in feet_info]
    report['knees'] = []
    report['heel_frames'] = [np.flatnonzero(info[3]).tolist() for info in feet_info]
    report['restored_frames'] = [np.flatnonzero(info[4]).tolist() for info in feet_info]
    for side,(pivot,grounded,before,repair,restored,targets) in enumerate(feet_info):
        if grounded.any():
            idx = LEGS[side][1]
            gap = knee_gaps(w[:,idx,:3,3],v,up,level)
            # Skin near the patella is deformed by both bones. Feed its
            # measured residual back into the solve, not a mesh translation.
            bias = np.zeros(len(world))
            # A rolling toe constrains both links. The nearest patch of
            # knee skin can move by much less than the requested correction.
            # Re-evaluate the actual mesh and keep the original acceptance
            # thresholds, including on the last frame of a cropped kneel.
            best=None
            for _ in range(6):
                if gap[grounded].min()>.001 and gap[grounded].max()<.0065:
                    break
                residual=np.max(np.abs(gap[grounded]-.003))
                if best is not None and residual>=best-.00002:
                    break
                best=residual
                bias[grounded] += np.clip(.003-gap[grounded],-.012,.012)
                l = None if legs is None else legs[:,side]
                lw = None if leg_weight is None else leg_weight[:,side]
                fit_leg(world,native,q,fps,side,l,lw,focal,center,skin,support,supported[:,side],pelvis,root,extended[:,side],plants[side],transition[:,side],seats[side],bias,crossings[side],fold,exchanges)
                v,j,w = surface(runtime,q,translation)
                gap = knee_gaps(w[:,idx,:3,3],v,up,level)
            report['knees'].append([side,round(float(gap[grounded].min()*1000),2),
                                         round(float(gap[grounded].max()*1000),2)])
    new_floor = np.column_stack([(v[:,ids]@up).min(1)-level for ids in soles])
    blocked = supported | np.stack([r[1]|r[4] for r in feet_info],axis=1)
    lifted = lift_free_sole(w,q,native,new_floor,blocked,up,fps)
    if lifted.any():
        v,j,w = surface(runtime,q,translation)
        new_floor = np.column_stack([(v[:,ids]@up).min(1)-level for ids in soles])
    report['swing_lift_mm'] = float(lifted.max()*1000)
    if not all(np.isfinite(obj).all() for obj in (w,q,v,j,translation)):
        return {'status':'rejected','reasons':['nonfinite']}
    # A sudden heel/flat switch can move a fully extended knee in one
    # sample. Never change an earlier recovery, pivot or kneeling contact.
    protected = np.column_stack([r[0]|r[1]|r[3]|r[4] for r in feet_info]) | transition
    rolling,report['rolls'] = ease_rolls(q,w,v,support,native,fps,protected,
                                lambda ids,pose: surface(runtime,pose,translation[ids]))
    if rolling.any():
        v,j,w = surface(runtime,q,translation)
        new_floor = np.column_stack([(v[:,foot]@up).min(1)-level for foot in soles])
    if allow_wrists and not sweeps and 'poses' in native:
        from reference_pose.wrist_recovery import corroborated, recover, check_change, verify_pins
        # Protect planted and approaching palms on both sides, including
        # intervals added by the surface fit. Only arm rotations can change.
        stop = bearing.any(1) | np.logical_or.reduce([p[0] for p in patches])
        for side,(_,_,wrist) in enumerate(ARM_CHAINS):
            low = (v[:,ids[side]]@up).min(1)-level < .11
            pins = corroborated(w,native['transforms'],xy,scores,secondary,focal,center,
                                side,fps,stop|low)
            if pins is None:
                continue
            active = pins[2]
            hull = arm_clearance(v,faces,inside[:,side])
            test = recover(w,native,q,xy,scores,secondary,focal,center,side,fps,pins,hull)
            if not check_change(q,test,wrist,fps,active):
                continue
            vv,jj,ww = surface(runtime,test[active],translation[active])
            if (not all(np.isfinite(x).all() for x in (vv,jj,ww))
                    or (vv[:,ids[side]]@up).min()-level<.055):
                continue
            changed = w[:,wrist,:3,3].copy()
            changed[active] = ww[:,wrist,:3,3]
            proof = verify_pins(w[:,wrist,:3,3],changed,xy[:,9+side],focal,center,pins)
            if proof is not None:
                q = test
                v[active],j[active],w[active] = vv,jj,ww
                report.setdefault('visible_wrists',{})['lr'[side]]=proof
        if report.get('visible_wrists'):
            new_floor = np.column_stack([(v[:,foot]@up).min(1)-level for foot in soles])
    # Only the image-confirmed stationary knee has a world-space hold.
    # Measure tangential sliding separately from the skin-to-floor distance.
    report['knee_slide_mm'] = 0.
    for item in report['knee_locks']:
        joint = 69 if item['side']=='l' else 74
        xyz = w[item['start']:item['end']+1,joint,:3,3]
        contact = xyz-(xyz@up)[:,None]*up
        extent = float(np.linalg.norm(np.ptp(contact,axis=0))*1000.)
        report['knee_slide_mm'] = max(report['knee_slide_mm'],extent)
    collision = forearm_inside_torso(w,v,faces,focal).any(2) & ~inside
    report.update(planted_drift(world,w,skin,v,feet_info,soles,supported,shift,up,rolling))
    repaired = np.column_stack([i[3]|i[4] for i in feet_info])
    report['contact_frames'] = (supported|repaired).sum(0).tolist()
    expected = np.stack([patch[2] for patch in patches],axis=1)
    hard = np.column_stack([p[1] for p in patches])
    constrained = hard | (hold & ~np.column_stack([p[0] for p in patches]))
    palm = np.linalg.norm(w[...,:3,3][:,[15,43]]-expected,axis=2)[constrained].max(initial=0.)
    new_hand = np.column_stack([(v[:,ix]@up).min(1)-level for ix in ids])
    report['hand_penetration_mm'] = (np.minimum(0.,new_hand-np.minimum(hand_gap,0.)).min(0)*1000).tolist()
    report['contact_gap_mm'] = float(max(new_hand[hard].max(initial=0.),
                                         new_floor[repaired].max(initial=0.))*1000)
    report['hand_min_mm'] = np.round(np.stack([hand_gap.min(0),new_hand.min(0)])*1000,2).tolist()
    report['collision'] = np.argwhere(collision).tolist()
    report['floor_min_mm'] = (new_floor.min(0)*1000).tolist()
    report['floor_penetration_mm'] = (np.minimum(0.,new_floor-np.minimum(old_floor,0.)).min(0)*1000).tolist()
    report['palm_drift_mm'] = float(palm*1000)
    tracks = [('arms',[[14,15],[42,43]],(arms,arm_weight)),
              ('legs',[[69,70],[74,75]],(legs,leg_weight))]
    report['image_mm'] = visible_errors(baseline,w,tracks,focal,center)
    for name,chain in [('upper',[4,7,13,41]),('arms',[14,15,29,42,43,57]),('legs',[68,69,70,73,74,75])]:
        report[name] = [continuity(y,chain) for y in (baseline,w)]
    report['reasons'] = reject_reasons(report,q,w,v,fps)
    if sweeps and not report['reasons']:
        reason = check_swing(sweeps,baseline[...,:3,3],w[...,:3,3],arms,arm_weight,
                             v,faces,focal,center,fps)
        if reason:
            report['reasons'].append(reason)
    if report['reasons'] and report.get('visible_wrists'):
        retry = refine(folder,evidence,allow_recovery=allow_recovery,allow_wrists=False)
        retry['wrists_rejected'] = report['reasons']
        return retry
    if report['reasons'] and (fold is not None or sweeps or exchanges or cropped):
        # The optional prior cannot veto the ordinary path. No output has
        # been written yet. Keep the original acceptance gates on both runs.
        retry = refine(folder,evidence,allow_recovery=False,allow_wrists=allow_wrists)
        retry['recovery_rejected'] = report['reasons']
        return retry
    if 'nonfinite' in report['reasons']:
        return {'status':'rejected','reasons':['nonfinite']}
    if not report['reasons']:
        params['poses'] = q
        params['translation'] = translation
        shape['vertices_camera'],shape['joints_camera'],motion['transforms'] = v,j,w
        params['motion_path_verified'] = np.array(True)
        save_result(folder,params,shape,motion)
        report['status'] = 'applied'
    else:
        report['status'] = 'rejected'
    return report


if __name__=='__main__':
    body = Path(sys.argv[1])
    observed = Path(sys.argv[2]) if len(sys.argv)>2 else body/'motion_landmarks.npz'
    result = refine(body, observed)
    if result['status']!='already_applied':
        report_path = body/'motion_path_report.json'
        pending = report_path.with_suffix('.tmp')
        pending.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
        pending.replace(report_path)
    print('MOTION_PATH',result['status'],result.get('reasons',[]),flush=True)
