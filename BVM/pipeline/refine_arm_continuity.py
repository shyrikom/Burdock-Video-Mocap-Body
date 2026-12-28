"""Recover continuous arm tracks in the final capture, including across occlusion."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pose.native_files import read_gray
from mha_reference.paths import ENGINE
from reference_pose.frame_fit import fit_frames
from pipeline.refine_limb_correspondence import tracked_limbs
from pipeline.refine_limb_depth import archive, read, world_rotations
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces, torso_ray_depths
from reference_pose.automatic_support import runs
from reference_pose.leg_tracks import transport
from reference_pose.limb_depth import project


def observations(folder, frames, raw, scores, alternate, scale, fps):
    target, trust = tracked_limbs(raw,scores,alternate,'arms',scale,fps)
    main = raw[:,[[7,9],[8,10]]]
    secondary = alternate[:,[[7,62],[8,41]]]
    same_side = np.linalg.norm(main-secondary[...,:2],axis=-1)<max(5.,.09*scale)
    same_side &= (secondary[...,2]>.60) & (scores[:,[[7,9],[8,10]]]>2.6)
    trust = np.where(same_side,np.maximum(trust,.83),np.minimum(trust,.59))
    target = np.where(same_side[...,None],.45*main+.55*secondary[...,:2],target)

    # The distal point on a visible shoulder side may have the other
    # detector's label. Extend an image-supported reappearance beyond
    # the frames where both models happened to label the same point.
    wrists = [62,41]
    preview = folder/'source'
    # Source previews keep the original indices for a range starting mid-video.
    images = [read_gray(preview/f'frame_{int(i):04d}.jpg')
              for i in frames]
    for side in range(2):
        alias = alternate[:,wrists[1-side]]
        elbow = alternate[:,7+side]
        frame_x = raw[:,5:7,0]
        shoulder_mean = frame_x.mean(1)
        separated = np.maximum(frame_x.min(1)-alias[:,0],alias[:,0]-frame_x.max(1))
        agree = (~same_side[:,side,1] & (separated>.11*scale) & (alias[:,2]>.66)
                 & (np.linalg.norm(main[:,side,1]-alias[:,:2],axis=1)<.10*scale)
                 & (np.linalg.norm(main[:,side,0]-elbow[:,:2],axis=1)<.15*scale)
                 & (elbow[:,2]>.47))
        for lo,hi in runs(agree):
            if hi-lo<2:
                continue
            adopted = set(range(lo,hi))
            for anchor, direction in ((lo,-1),(hi-1,1)):
                for neighbor in range(anchor+direction,anchor+direction*(max(2,round(.135*fps))+1),direction):
                    if not 0<=neighbor<len(frames):
                        break
                    # Both detectors have recovered this side. Extending
                    # the alias here would put both wrists on the same hand
                    # until the extension times out, then snap one back.
                    recovered = (same_side[neighbor,side,1] or
                                 (secondary[neighbor,side,1,2] > .80
                                  and np.linalg.norm(main[neighbor,side,1]-secondary[neighbor,side,1,:2])<.085*scale))
                    if (recovered
                            and np.linalg.norm(target[neighbor,side,1]-alias[neighbor,:2])>.20*scale):
                        break
                    other_x = alias[neighbor,0]-shoulder_mean[neighbor]
                    anchor_x = alias[anchor,0]-shoulder_mean[anchor]
                    delta = alias[neighbor,:2]-alias[anchor,:2]
                    if (other_x*anchor_x<=0 or separated[neighbor]<-.10*scale
                            or alias[neighbor,2]<.64 or np.linalg.norm(delta)>.27*scale):
                        break
                    if images[anchor] is not None and images[neighbor] is not None:
                        tracked, valid = transport(images[anchor],images[neighbor],alias[anchor:anchor+1,:2])
                        if valid[0] and np.linalg.norm(tracked[0]-alias[neighbor,:2])>.12*scale:
                            break
                    adopted.add(neighbor)
                    anchor = neighbor
            ids = np.array(sorted(adopted))
            target[ids,side,1] = alias[ids,:2]
            trust[ids,side,1] = np.where(agree[ids],.99,.88)
            # Only one side can occupy the visible wrist position.
            duplicate = np.linalg.norm(target[ids,1-side,1]-alias[ids,:2],axis=1)<.19*scale
            trust[ids[duplicate],1-side,1] = 0.

    # Two distinct wrists sometimes receive the same pixel until they
    # separate. Keep the visible detection, not two constraints on one ray.
    merged = np.linalg.norm(main[:,0,1]-main[:,1,1],axis=1) < .11*scale
    merged &= np.linalg.norm(secondary[:,0,1,:2]-secondary[:,1,1,:2],axis=1) < .13*scale
    apart = np.linalg.norm(main[:,0,0]-main[:,1,0],axis=1) > .27*scale
    for side in range(2):
        other = 1-side
        weaker = secondary[:,side,1,2]+.10 < secondary[:,other,1,2]
        trust[merged & apart & weaker,side,1] = np.minimum(trust[merged & apart & weaker,side,1],.46)
    usable = trust>.72
    for side in range(2):
        for i in range(1,len(frames)-1):
            if any(images[j] is None for j in (i-1,i,i+1)):
                continue
            p = target[i,side]
            prev, has_prev = transport(images[i],images[i-1],p)
            after, has_after = transport(images[i],images[i+1],p)
            # A spike rejected by both directions cannot define a visible
            # turning point. Keep the observations on the neighbouring frames.
            finite = has_prev & has_after & usable[i-1,side] & usable[i+1,side]
            miss = np.minimum(np.linalg.norm(prev-target[i-1,side],axis=1),
                              np.linalg.norm(after-target[i+1,side],axis=1))
            spike = np.linalg.norm(target[i-1,side]+target[i+1,side]-2.*p,axis=1)
            wrong = finite & (miss>.16*scale)&(spike>.30*scale)&(trust[i,side]<.96)
            trust[i,side,wrong] = .36
    return target,trust


def motion_features(points):
    relative = points[:,1:]-points[:,:1]
    acceleration = np.diff(relative,n=2,axis=0)
    return np.linalg.norm(acceleration,axis=-1),abs(acceleration[...,2])


def occluded_contact_partner(target, trust, body, witnesses, near_floor, scale, fps):
    """Keep the other hand separate from a visible support when it vanishes."""
    target,trust=target.copy(),trust.copy()
    inferred=np.zeros(trust.shape[:2],bool)
    shoulder=body[:,5:7]
    for side in range(2):
        other=1-side
        # The clear hand is the one on the floor. The other one's detected
        # side can persist even when its position came from the same hand.
        hidden=(trust[:,side,1]<.48)&(trust[:,other,1]>.76)&near_floor[:,other]
        independent=witnesses[:,[62,41][side],:2]
        relative=target[:,side,1]-shoulder[:,side]
        for start,stop in runs(hidden):
            if stop-start<max(4,round(.16*fps)) or start<2:
                continue
            lo=max(0,start-round(.22*fps))
            seen=np.flatnonzero(trust[lo:start,side,1]>.72)+lo
            if not len(seen):
                continue
            first=seen[-1]
            if np.linalg.norm(target[first,side,1]-target[first,other,1])<.46*scale:
                continue
            ids=np.arange(start,stop)
            seed=shoulder[ids,side]+relative[first]
            different=np.linalg.norm(independent[ids]-target[ids,other,1],axis=1)>.43*scale
            plausible=np.linalg.norm(independent[ids]-seed,axis=1)<.55*scale
            if np.count_nonzero(different&plausible)<3:
                continue
            next_ids=np.flatnonzero((trust[stop:min(len(trust),stop+4),side,1]>.74))+stop
            if len(next_ids):
                last=next_ids[0]
                gain=(ids-first)/(last-first)
                seed+=gain[:,None]*(relative[last]-relative[first])
            target[ids,side,1]=seed
            trust[ids,side,1]=.64
            inferred[ids,side]=True
    return target,trust,inferred


def fit(points, target, trust, focal, center, fps, protected, boundary=None, hull=None):
    count = len(points)
    bone = np.diff(points,axis=1)
    length = np.linalg.norm(bone,axis=2,keepdims=True)
    initial = bone/length
    base = project(points[:,1:],focal,center)
    allowance = (30./fps)**2
    sigma = max(2.,focal*.00215)
    secure = trust>.74
    weight = np.where(secure,2.7*np.maximum(trust-.56,.12),.12+.53*trust)
    target = np.where((trust>.48)[...,None],target,base)
    target[protected] = base[protected]
    weight[protected] = 15.
    seen = np.minimum.reduce([trust[:-2],trust[1:-1],trust[2:]],axis=0)
    witnessed = np.diff(target,n=2,axis=0)*np.clip((seen-.62)/.20,0.,1.)[...,None]
    smooth = 1. + (1.-seen)*.75

    def evaluate(flat):
        directions = flat.reshape(count,2,3)
        norm = np.maximum(1.e-8,np.linalg.norm(directions,axis=2,keepdims=True))
        new = points[:,:1]+np.cumsum(length*directions/norm,axis=1)
        return new,norm[...,0]

    fractions = np.linspace(0.,1.,7)[None,:,None]
    def residual(flat):
        new,norm = evaluate(flat)
        delta = new-points[:,1:]
        pixels = project(new,focal,center)
        absolute = (new-points[:,:1])[...,2]
        local = np.column_stack(((weight[...,None]*(pixels-target)/sigma).reshape(count,4),
                                 delta[...,2]/.16, (norm-1.)*6.,
                                 (flat.reshape(count,6)-initial.reshape(count,6))*.48))
        movement = np.column_stack(((smooth[...,None]*(np.diff(pixels,n=2,axis=0)-witnessed)
                                    /(2.4*sigma*allowance)).reshape(count-2,4),
                                    np.diff(absolute,n=2,axis=0)/(.017*allowance)))
        collision = np.empty(0)
        if hull is not None:
            axes, limits, gate = hull
            samples=new[:,0,None]*(1.-fractions)+new[:,1,None]*fractions
            outside=np.max(samples@axes.T-limits[:,None],axis=2)
            collision=np.maximum(0.,.014-outside)*gate[:,None]/.007
        elif boundary is not None:
            mix,limit,orientation = boundary
            depth = new[:,0,2,None]*(1.-mix)+new[:,1,2,None]*mix
            collision = np.maximum(0.,(depth-limit)*orientation)/.012
        return np.r_[local.ravel(),movement.ravel(),collision.ravel()]

    size = 14*count+6*(count-2)
    constraint_width = 7 if hull is not None else (0 if boundary is None else boundary[1].shape[1])
    constraints = count*constraint_width
    mask=lil_matrix((size+constraints,count*6),dtype=np.int8)
    for i in range(count):
        mask[14*i:14*(i+1),6*i:6*(i+1)]=1
    for i in range(count-2):
        mask[14*count+6*i:14*count+6*(i+1),6*i:6*(i+3)]=1
    if constraint_width:
        for i in range(count):
            mask[size+i*constraint_width:size+(i+1)*constraint_width,6*i:6*(i+1)]=1
    result = fit_frames(residual,initial.ravel(),jac_sparsity=mask.tocsr(),max_nfev=82,ftol=.00013)
    return np.concatenate((points[:,:1],evaluate(result.x)[0]),axis=1)


def wrist_layers(poses, chain, core):
    result = poses.copy()
    wrist = chain[-1]-1
    rot = Rotation.from_matrix(poses[:,wrist])
    speed = (rot[1:]*rot[:-1].inv()).magnitude()
    abrupt = np.r_[False, np.maximum(speed[:-1],speed[1:])>.66, False]&core
    valid = np.flatnonzero(~abrupt)
    edit = np.flatnonzero(abrupt)
    # Local hand rotation can change without moving either hinge.
    if len(valid)>1 and len(edit):
        result[edit,wrist] = Slerp(valid,rot[valid])(edit).as_matrix()
    return result


def refine(folder,evidence):
    motion = archive(folder/'solved/transforms.npz')
    params = archive(folder/'final_parameters.npz')
    original = archive(evidence)
    frames = params['source_frames']
    report = {'applied':[],'rejected':[]}
    if len(frames)<7 or not np.array_equal(frames,original['source_frames']):
        return report
    if params.get('arm_continuity_verified') or read(folder/'camera_motion_report.json').get('status')!='stationary':
        return report
    world = motion['transforms']
    geometry = archive(folder/'solved/geometry.npz')
    mesh=geometry['vertices_camera']
    native=archive(folder/'native_cache.npz')
    support=archive(folder/'support.npz')
    up, plane = support['ground_normal'],support['ground_offset']
    meta=read(folder/'manifest.json')
    focal,center,fps=meta['focal_px'],np.asarray(meta['image_size'])/2,meta['fps']
    rows=read(folder/'observations.json')
    primary=np.asarray([r['xy'] for r in rows])
    scores=np.asarray([r['scores'] for r in rows])
    scale=max(25.,np.median(np.linalg.norm(primary[:,5:7].mean(1)-primary[:,11:13].mean(1),axis=1)))
    soles=np.union1d(support['sole_left'],support['sole_right'])
    aims,trusts=observations(folder,frames,primary,scores,original['xyc'],scale,fps)
    palm_height=world[..., :3,3][:,[15,43]]@up-plane
    near_floor=palm_height<.155
    aims,trusts,inferred=occluded_contact_partner(aims,trusts,primary,original['xyc'],near_floor,scale,fps)
    sys.path.insert(0,str(ENGINE))
    from reference_pose.native_surface import decoder, surface, save_result
    faces=torso_faces(np.asarray(read(folder/'topology.json')),archive(folder/'skinning.npz')['weights'],
                      read(folder/'skin_joint_names.json'))
    engine=None
    for side,chain in enumerate(ARM_CHAINS):
        p=world[..., :3,3][:,chain].astype(float)
        pix=project(p[:,1:],focal,center)
        source,trust=aims[:,side],trusts[:,side]
        error=(np.linalg.norm(pix-source,axis=2))
        jerk,depth=motion_features(p)
        acc=np.linalg.norm(np.diff(pix,n=2,axis=0),axis=2)
        source_acc=np.linalg.norm(np.diff(source,n=2,axis=0),axis=2)
        visible=np.minimum.reduce((trust[:-2],trust[1:-1],trust[2:]))>.74
        unexplained=(~visible) | (acc>source_acc*1.28+3.) | (error[1:-1]>max(6.,.085*scale))
        rate=(30./fps)**2
        peak = (acc>max(12.,.155*scale)*rate)&unexplained
        peak |= (jerk>.125*rate)&unexplained
        peak |= depth>.072*rate
        trouble=np.r_[False,peak.any(1),False]
        trouble |= inferred[:,side] & (error[:,1]>.14*scale)
        protected = near_floor[:,side] & ~inferred[:,side]
        trouble &= ~protected
        if not trouble.any():
            continue
        radius=max(2,round(.125*fps))
        window=np.convolve(trouble,np.ones(radius*2+1,dtype=int),'same')>0
        for start,stop in runs(window & ~protected):
            ids=np.arange(start,stop)
            if len(ids)<5 or not trouble[ids].any():
                continue
            fixed=np.zeros(len(ids),bool)
            fixed[0] = start>0
            fixed[-1] = stop<len(p)
            local=p[ids]
            target=source[ids]
            witness=trust[ids]
            baseline=world[ids]
            inside0=forearm_inside_torso(baseline,mesh[ids],faces,focal)[:,side].any(1)
            angle0=params['poses'][ids]
            attempts=[]
            constraint_rays=None
            hull=None
            first_solution = None
            for attempt in (0,1,2,3,4):
                if attempt in (0,3,4):
                    boundary=None
                else:
                    mix=np.linspace(0.,1.,7)
                    front,back=torso_ray_depths(constraint_rays,mesh[ids],faces,focal)
                    side_hint=np.median(local[:,1,2]-baseline[:,4,2,3])>0
                    behind=side_hint if attempt==1 else not side_hint
                    sign=-1 if behind else 1
                    depth_limit=np.median(back if behind else front,axis=-1)-sign*.039
                    depth_limit=np.where(np.isfinite(depth_limit),depth_limit,sign*100.)
                    boundary=(mix,depth_limit,sign)
                if attempt==3:
                    lattice=np.indices((3,3,3)).reshape(3,-1).T-1
                    axes=lattice[np.any(lattice,axis=1)].astype(float)
                    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
                    skin=mesh[ids][:,np.unique(faces)]
                    limit=(skin@axes.T).max(1)
                    hull=(axes,limit,~inside0)
                else:
                    hull=None
                # The last attempt uses the unconstrained candidate again,
                # with a different collision repair. Reuse exactly its bones.
                if attempt == 4:
                    bones = first_solution
                else:
                    bones=fit(local,target,witness,focal,center,fps,fixed,boundary,hull=hull)
                    if attempt == 0:
                        first_solution = bones
                if fixed.any():
                    bones[fixed]=local[fixed]
                q=world_rotations(angle0,params['translation'][ids],native,baseline,chain,bones,False)
                q=wrist_layers(q,chain,~fixed)
                if engine is None:
                    engine=decoder(ENGINE,params,native)
                v,j,w=surface(engine,q,params['translation'][ids])
                change=forearm_inside_torso(w,v,faces,focal)[:,side].any(1)&~inside0
                collision_ids = ids[change]
                if attempt==0:
                    segment=w[...,:3,3][:,chain[1:]]
                    fractions=np.linspace(0.,1.,7)[None,:,None]
                    constraint_rays=segment[:,0,None]*(1.-fractions)+segment[:,1,None]*fractions
                if change.any() and attempt==4 and change.sum()<len(ids)*.62:
                    relative = q@angle0.transpose(0,1,3,2)
                    rotation = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(*q.shape[:2],3)
                    for _ in range(3):
                        distance = np.min(abs(ids[:,None]-collision_ids),axis=1)
                        blend = np.clip(distance/2.3,0,1)
                        mats = Rotation.from_rotvec((rotation*blend[:,None,None]).reshape(-1,3)).as_matrix()
                        q = mats.reshape(angle0.shape).astype(angle0.dtype)@angle0
                        v,j,w=surface(engine,q,params['translation'][ids])
                        change=forearm_inside_torso(w,v,faces,focal)[:,side].any(1)&~inside0
                        if not change.any():
                            break
                        collision_ids=np.union1d(collision_ids,ids[change])
                if change.any():
                    attempts.append(dict(collision=frames[collision_ids].tolist()))
                    continue
                new = w[...,:3,3][:,chain]
                # Include both seams in the comparison. The candidate must
                # reduce unsupported peaks while preserving credible image pins.
                neighborhood=np.arange(max(0,start-2),min(len(p),stop+2))
                context=p[neighborhood].copy()
                context[ids-neighborhood[0]]=new
                before=p[neighborhood]
                old_variation, old_depth=motion_features(before)
                new_variation, new_depth=motion_features(context)
                max_measure=lambda a:float(np.quantile(a,.96))
                measure=[max_measure(a) for a in (old_variation,new_variation)]
                measure_depth=[max_measure(a) for a in (old_depth,new_depth)]
                select=(witness>.74)&(~fixed[:,None])
                errors=[np.linalg.norm(project(a[:,1:],focal,center)-target,axis=2)[select]
                        for a in (local,new)]
                allowed=np.where(witness[select]>.95,max(6.,.055*scale),max(8.,.084*scale))
                sole_drift=np.linalg.norm(v[:,soles]-mesh[ids][:,soles],axis=2).max()
                overshoot=errors[1]-errors[0]-allowed
                pinned_ok=(not errors[0].size or (np.quantile(overshoot,.94)<=0. and
                                                  overshoot.max()<=.10*scale))
                if (pinned_ok and sole_drift<.001 and measure[1] < .91*measure[0]
                        and measure_depth[1] < max(.06,1.04*measure_depth[0])):
                    p[ids]=new
                    params['poses'][ids],mesh[ids],geometry['joints_camera'][ids],world[ids]=q,v,j,w
                    report['applied'].append(dict(side=side,frames=[int(frames[start]),int(frames[stop-1])],
                                                  peak_mm=[x*1000 for x in measure],
                                                  depth_mm=[x*1000 for x in measure_depth],
                                                  anchors=int(select.sum()),
                                                  method=attempt,
                                                  projection_px=[float(a.mean()) for a in errors] if errors[0].size else []))
                    break
                attempts.append(dict(peak_mm=[m*1000 for m in measure],depth_mm=[m*1000 for m in measure_depth],
                                     projection_px=[float(a.mean()) for a in errors] if errors[0].size else [],
                                     pin_overshoot_px=float(overshoot.max(initial=0)),pinned=bool(pinned_ok)))
            else:
                report['rejected'].append(dict(side=side,frames=[int(frames[start]),int(frames[stop-1])],attempts=attempts))
    if report['applied']:
        params['arm_continuity_verified']=np.array(True)
        save_result(folder,params,geometry,motion)
    return report


if __name__=='__main__':
    folder,evidence=map(Path,sys.argv[1:])
    (folder/'arm_continuity_report.json').write_text(json.dumps(refine(folder,evidence),indent=2),encoding='utf8')
