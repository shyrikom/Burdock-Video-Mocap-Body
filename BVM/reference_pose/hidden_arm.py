"""Reconstruct an occluded arm in the chest frame using visible boundary poses."""
import numpy as np
from scipy.spatial.transform import Rotation

from .arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_occlusion
from .contact import between
from .grip import set_world, world_fk


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def agreed_occlusion(first, second, measured=None):
    # An elbow may remain visible even when the distal hand has gone behind
    # the body. Preserve that anchor and only reconstruct the distal joints.
    wrists = (first[:,:,1]|first[:,:,2]) & (second[:,:,1]|second[:,:,2])
    if measured is not None:
        # A missing wrist ray in one solve can be a tracking jump across the
        # silhouette. Extend only where the other solve sees occlusion and
        # the original detector itself has weak wrist evidence.
        wrists |= (first[:,:,1]|first[:,:,2]|second[:,:,1]|second[:,:,2]) & (measured<2.7)
    elbows = first[:,:,0]&second[:,:,0]
    for track in (wrists,elbows):
        for s in range(2):
            for a,b in runs(~track[:,s]):
                if b-a==1 and a>0 and b<len(track):
                    track[a,s]=True
            for a,b in runs(track[:,s]):
                if b-a<2:track[a:b,s]=False
    return elbows,wrists


def relative_rotations(world, chain):
    rotations=world[:,[4,*chain],:3,:3]
    return rotations[:,:-1].transpose(0,1,3,2)@rotations[:,1:]


def repair_track(source, motion, hidden, fps):
    angles=source.copy()
    for lo,hi in runs(hidden):
        before=lo-1
        after=hi
        if before<0 and after>=len(source):continue
        indices=np.arange(lo,hi)
        corrected=motion[indices]
        offsets=np.zeros((2,3))
        rates=np.zeros_like(offsets)
        for k,anchor in enumerate((before,after)):
            if not 0<=anchor<len(source):continue
            offsets[k]=Rotation.from_matrix(source[anchor]@motion[anchor].T).as_rotvec()
            outer=anchor+(-1 if k==0 else 1)
            if 0<=outer<len(source) and not hidden[outer]:
                neighbour=Rotation.from_matrix(source[outer]@motion[outer].T).as_rotvec()
                rate=(offsets[k]-neighbour)/(anchor-outer)
                rates[k]=rate*min(1.,np.deg2rad(240)/fps/max(np.linalg.norm(rate),1.e-9))
        if before>=0 and after<len(source):
            steps=after-before
            u=(indices-before)/steps
            u2=u*u
            w0=2*u*u2-3*u2+1
            w1=1-w0
            h0=(u*u2-2*u2+u)*min(steps,.28*fps)
            h1=(u*u2-u2)*min(steps,.28*fps)
            offset=w0[:,None]*offsets[0]+w1[:,None]*offsets[1]+h0[:,None]*rates[0]+h1[:,None]*rates[1]
        else:
            k=0 if before>=0 else 1
            distance=indices-(before if k==0 else after)
            amount=np.exp(-abs(distance)/(.23*fps))
            offset=amount[:,None]*(offsets[k]+distance[:,None]*rates[k])
        angles[indices]=Rotation.from_rotvec(offset).as_matrix()@corrected
    return angles


def elbow_with_fixed_wrist(chain, preferred, max_turn):
    shoulder,elbow,wrist=chain
    axis=wrist-shoulder
    distance=np.linalg.norm(axis)
    if distance<1.e-6:return elbow
    axis/=distance
    centre=shoulder+axis*((elbow-shoulder)@axis)
    radius=np.linalg.norm(elbow-centre)
    start=elbow-centre
    tangent=np.cross(axis,start)
    pole=preferred-centre
    turn=np.arctan2(pole@tangent,pole@start)
    turn=np.clip(turn,-max_turn,max_turn)
    return centre+np.cos(turn)*start+np.sin(turn)*tangent


def reconstruct(world, params, seed, motion_world, elbows, wrists, fps):
    poses=params['poses'].copy()
    for side,chain in enumerate(ARM_CHAINS):
        elbow_hidden=elbows[:,side]
        wrist_hidden=wrists[:,side]
        active=np.stack([elbow_hidden&wrist_hidden,wrist_hidden,wrist_hidden],axis=1)
        source=relative_rotations(world,chain)
        motion=relative_rotations(motion_world,chain)
        predicted=[repair_track(source[:,j],motion[:,j],active[:,j],fps) for j in range(3)]
        prior_arm=repair_track(source[:,0],motion[:,0],elbow_hidden,fps)
        allowance=np.zeros(len(world))
        for lo,hi in runs(elbow_hidden):
            taps=np.arange(1,hi-lo+1)
            allowance[lo:hi]=np.minimum(taps,taps[::-1]).clip(0,.13*fps)/(.13*fps)
        for i in np.flatnonzero(wrist_hidden|elbow_hidden):
            if not active[i,1]:
                # The torso hides the elbow but the wrist is still observed.
                # Only the bend plane is ambiguous, on the fixed two-bone arc.
                current=world[i]
                arm,fore,hand=chain
                points=current[list(chain),:3,3]
                heading=current[4,:3,:3]@prior_arm[i]
                preferred=points[0]+heading@seed['offsets'][fore]
                elbow=elbow_with_fixed_wrist(points,preferred,np.deg2rad(12.)*allowance[i])
                for j,old,new in ((arm,points[1]-points[0],elbow-points[0]),
                                  (fore,points[2]-points[1],points[2]-elbow)):
                    evaluated=world_fk(poses[i],params['translation'][i],seed)
                    set_world(poses[i],evaluated,j,between(old,new)@current[j,:3,:3],seed)
                evaluated=world_fk(poses[i],params['translation'][i],seed)
                set_world(poses[i],evaluated,hand,current[hand,:3,:3],seed)
                continue
            real=world[i,4,:3,:3]
            for rank,joint in enumerate(chain):
                real=real@predicted[rank][i]
                if active[i,rank]:
                    evaluated=world_fk(poses[i],params['translation'][i],seed)
                    set_world(poses[i],evaluated,joint,real,seed)
    return poses


def guarded_reconstruction(poses, translation, seed, world, mesh, faces, hidden, focal, fps):
    """Use the framewise 3D prior only inside supported occlusions."""
    elbows, wrists = hidden[..., 0], hidden[..., 1]
    proposed = reconstruct(world, dict(poses=poses, translation=translation), seed,
                           seed['transforms'], elbows, wrists, fps)
    result = poses.copy()
    accepted = []

    def peak_steps(w, chain):
        rotations = relative_rotations(w, chain)
        delta = rotations[1:] @ rotations[:-1].swapaxes(-1, -2)
        return np.degrees(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()).reshape(-1, 3).max(0)

    for side, chain in enumerate(ARM_CHAINS):
        joints = np.asarray(chain)-1
        for lo, hi in runs(wrists[:, side]):
            if hi-lo < 2:
                continue
            region = slice(lo, hi)
            before = max(0, lo-1)
            section = slice(before, min(len(world), hi+1))
            old_steps = peak_steps(world[section], chain)
            if old_steps.max() < 300/fps:
                continue

            old = poses[region][:, joints]
            delta = proposed[region][:, joints] @ old.swapaxes(-1, -2)
            offsets = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec()
            old_hidden, _ = torso_occlusion(world[region, chain[-1], :3, 3], mesh[region], faces, focal)
            old_inside = forearm_inside_torso(world[region], mesh[region], faces, focal)[:, side]
            for strength in (1., .65, .35):
                changes = Rotation.from_rotvec(strength*offsets).as_matrix().reshape(old.shape) @ old
                trial = poses[region].copy()
                trial[:, joints] = changes
                fitted = np.array([world_fk(q, t, seed) for q, t in zip(trial, translation[region])])
                window = world[section].copy()
                window[lo-before:hi-before] = fitted
                steps = peak_steps(window, chain)
                # Require a real reduction at the seam, including both visible anchors.
                if steps.max() > .9*old_steps.max() or np.any(steps > old_steps + np.maximum(1., .1*old_steps)):
                    continue
                still_hidden, _ = torso_occlusion(fitted[:, chain[-1], :3, 3], mesh[region], faces, focal)
                if np.any(old_hidden & ~still_hidden):
                    continue
                inside = forearm_inside_torso(fitted, mesh[region], faces, focal)[:, side]
                if np.any(inside & ~old_inside):
                    continue
                result[lo:hi, joints] = changes
                accepted.append(dict(side=('left','right')[side], first=int(lo), last=int(hi-1),
                                     strength=strength, peak_before_deg=old_steps.tolist(),
                                     peak_after_deg=steps.tolist()))
                break
    return result, accepted
