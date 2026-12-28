"""Recover a stationary pivot split in depth by monocular ambiguity.

This correction is restricted to a stationary camera and an upright subject.
Two independently located feet and coherent upper-body reprojection error
are required. A genuine step in depth or a jump is not a planted pivot.
"""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from reference_pose.automatic_support import runs
from reference_pose.contact import two_bone
from reference_pose.limb_depth import project
from reference_pose.motion_path import blocks,differences,Equations
from reference_pose.path_support import length


def body_shift(x,xy,scores,alt,focal,center):
    """Estimate common translation from the hips, shoulders and face."""
    data=[]; good=[]
    for joints,k in (([68,73],11),([13,41],5),([10,11],1)):
        obs=xy[:,k:k+2].mean(1)
        # The auxiliary model omits the two wrist slots from its body
        # sequence. Shoulder/eye IDs agree, hip IDs are offset by two.
        first=k-2 if k==11 else k
        ref=alt[:,first:first+2,:2].mean(1)
        pts=x[:,joints]
        est=project(pts,focal,center).mean(1)
        scale=pts[:,:,2].mean(1)/focal
        reliable=(scores[:,k:k+2].min(1)>1.9)&(length(obs-ref)*scale<.115)
        reliable &= (alt[:,first:first+2,2].min(1)>.32)
        data.append(((.5*obs+.5*ref)-est)*scale[:,None])
        good.append(reliable)
    offsets=np.stack(data,axis=1)
    reliable=np.column_stack(good)
    common=np.median(offsets,axis=1)
    use=((length(offsets-common[:,None])<.115)&reliable).sum(1)>=2
    return common,use


def landing_flexion(x, shift, xy, scores, alt, up, focal, center, fps, hands):
    """Absorb the change of image scale by bending the legs at touchdown.

    Shifting the body along the ground plane to stop a depth slide can lift
    the head and both arms on screen, even as the feet stay in place. Use
    common upper body evidence, leaving the landing surface unchanged.
    """
    zero = np.zeros_like(shift)
    if not shift.any() or alt is None or up[1] > -.75:
        return zero
    prior, good = body_shift(x,xy,scores,alt,focal,center)
    moved, valid = body_shift(x+shift[:,None],xy,scores,alt,focal,center)
    gain = moved[:,1]-np.maximum(0.,prior[:,1])
    support = (good & valid & (moved[:,1]>.014) & (gain>.006)
               & (np.abs(shift[:,2])>.04) & ~hands.any(1))
    if support.sum() < max(3,round(fps*.09)):
        return zero
    correction = np.where(support,np.minimum(.078,np.minimum(moved[:,1],gain+.010)),0.)
    smooth = gaussian_filter1d(correction,max(1.,.045*fps))
    smooth *= np.clip(np.abs(shift[:,2])/.16,0.,1.)
    smooth[hands.any(1)] = 0.
    delta = -smooth[:,None]*up
    old = x[:,[68,73]]-x[:,[70,75]]
    if np.any(length(old+delta[:,None])>length(old)+1.e-5):
        return zero
    return delta


def find_pivot(x,gap,state,xy,scores,alt,residual,valid,focal,fps):
    """Find a gap bracketed by genuinely stationary contacts on the same foot."""
    result=[]
    for side in range(2):
        ankle=x[:,70+5*side]
        near=gap[:,side]<.036
        base=state[:,side]==3
        for lo,hi in runs(near):
            planted=np.flatnonzero(base[lo:hi])+lo
            if len(planted)<max(7,round(fps*.2)):
                continue
            z=ankle[planted,2]
            if np.ptp(z)<.38 or np.ptp(z)>1.4:
                continue
            if length(residual[lo:hi][valid[lo:hi]]).max(initial=0.)<.18:
                continue
            discontinuities=np.flatnonzero((abs(np.diff(z))>.38)&(np.diff(planted)<=.55*fps))
            if len(discontinuities)!=1:
                continue
            previous,following=planted[discontinuities[0]:discontinuities[0]+2]
            if np.max(abs(np.diff(ankle[previous:following+1,2])))*fps<3.2:
                continue
            key=15+side
            first=xy[:,key]
            second=alt[:,key-2,:2]
            scale=ankle[:,2]/focal
            good=(length(first-second)*scale<.076)&(alt[:,key-2,2]>.38)&(scores[:,key]>2.1)
            ref=np.median(second[previous:following+1],axis=0)
            same=(length(second-ref)*scale<.11)&(length(first-ref)*scale<.12)&good
            same &= np.abs(first[:,1]-ref[1])*scale<.066
            if not same[previous:following+1].all():
                continue
            a,b=int(previous),int(following)+1
            while a>lo and same[a-1]:a-=1
            while b<hi and same[b]:b+=1
            if min(previous-a+1,b-following)<max(3,round(.08*fps)):
                continue
            # Do not divide a continuous contact just because tracking failed.
            if (a>0 and state[a-1,side]>0) or (b<len(x) and state[b,side]>0):
                continue
            static=first[a:b,1][base[a:b]]
            if np.ptp(ankle[a:b,0])>.2 or np.ptp(static)*np.median(scale[a:b])>.092:
                continue
            result.append((side,a,b))
    return result


def _unit(vector):
    return vector/np.maximum(length(vector)[...,None],1.e-9)


def pivot_bend(native,side,anchored,hip,ankle,xy,scores,alt,focal,center,fps):
    """Check the camera-space leg before the erroneous split in foot depth.

    The same knee pixel can be explained by two bends on opposite sides of
    the hip-ankle line. Trust the original side only along an uninterrupted
    plant with two agreeing tracks and a coherent anatomical hinge.
    """
    weight=np.zeros(len(hip))
    direction=np.zeros(hip.shape,dtype=float)
    if native is None or 'transforms' not in native or not anchored.any():
        return direction,weight
    a,b,c=range(68+side*5,71+side*5)
    w=native['transforms']
    points=w[:,:,:3,3][:,[a,b,c]].astype(float)
    root,knee,tip=points.transpose(1,0,2)
    axis=_unit(ankle-hip)
    raw_axis=_unit(tip-root)
    radial=knee-root
    radial-=raw_axis*(radial*raw_axis).sum(1)[:,None]
    pole=_unit(radial-axis*(radial*axis).sum(1)[:,None])
    hinge=_unit(np.cross(axis,w[:,b,:3,2]))
    keys=np.array([11,13,15])+side
    scale=knee[:,2]/focal
    reliable=(length(radial)>.037)&((pole*hinge).sum(1)>.80)
    reliable&=anchored&(points[:,:,2].min(1)>.1)
    reliable&=(scores[:,keys].min(1)>2.)&(alt[:,keys-2,2].min(1)>.38)
    # The root is being repositioned. Compare the observed relative vectors.
    pred=project(points,focal,center)
    for measure,limit in ((xy[:,keys],.075),(alt[:,keys-2,:2],.11)):
        reliable&=length(np.diff(pred-measure,axis=1)).max(1)*scale<limit
    reliable&=length(xy[:,keys]-alt[:,keys-2,:2]).max(1)*scale<.11
    fade=max(2,round(.13*fps))
    for lo,hi in runs(reliable):
        if hi-lo<2*fade+max(1,round(.09*fps)):
            continue
        if (pole[lo:hi-1]*pole[lo+1:hi]).sum(1).min()<.50:
            continue
        direction[lo:hi]=_unit(gaussian_filter1d(pole[lo:hi],max(.55,fps*.021),axis=0,mode='nearest'))
        t=np.arange(hi-lo)+1
        u=np.minimum(1.,np.minimum(t,hi-lo+1-t)/fade)
        weight[lo:hi]=u*u*(3.-2.*u)
    return direction,weight


def planted_knee(middle,radius,axis,current,direction,weight,observed,focal,center):
    """Search only the confirmed side of the exact two-bone circle."""
    if weight<=0 or radius<1.e-5:
        return current
    pole=_unit(direction-axis*(axis@direction))
    if length(pole)<.99:
        return current
    turns=np.linspace(-.64,.64,65)
    trial=pole*np.cos(turns[:,None])+np.cross(axis,pole)*np.sin(turns[:,None])
    err=length(project(middle+radius*trial,focal,center)-observed)*middle[2]/focal
    cost=(err/.032)**2+(turns/.29)**2
    # Blend directions and restore the exact radius. An average of positions
    # inside the circle would shorten both bones.
    target=_unit(np.average(trial,axis=0,weights=np.exp(-.5*(cost-cost.min()))))
    base=_unit(current-middle)
    angle=np.arctan2(np.dot(np.cross(base,target),axis),np.dot(base,target))*weight
    return middle+radius*(base*np.cos(angle)+np.cross(axis,base)*np.sin(angle))


def projected_pivot(world,support,gap,xy,scores,alt,focal,center,fps,hands,native=None):
    """Jointly solve camera depth, hip translation and leg reach.

    One depth variable is shared by the entire broken plant. Other contacts
    keep their world locations. Swing depth changes taper into both boundaries.
    """
    if alt is None or xy is None or len(world)<14:
        return None
    up=support['ground_normal']
    x=world[...,:3,3]
    if abs(up[1])<.94 or abs(up[2])>.14:
        return None
    residual,valid=body_shift(x,xy,scores,alt,focal,center)
    if ((length(residual)>.18)&valid).sum()<max(4,.105*fps):
        return None
    state=support['state']
    candidates=find_pivot(x,gap,state,xy,scores,alt,residual,valid,focal,fps)
    if len(candidates)!=1:
        return None
    side,a,b=candidates[0]
    n=len(x)
    active=np.zeros(n,bool)
    active[max(0,a-round(fps*.48)):min(n,b+round(fps*.60))]=True
    if hands[active].any() or valid[active].mean()<.72:
        return None
    rate=30./fps
    root=x[:,1]
    feet=x[:,[70,75]]
    hips=x[:,[68,73]]
    length_max=length(np.diff(x[:,[[68,69,70],[73,74,75]]],axis=2)).sum(2)
    anchored=np.zeros((n,2),bool)
    anchored[a:b,side]=True
    free=(state<=0)&active[:,None]&~anchored
    # A stationary sole can rotate on its heel or toes. Its origin is not
    # a track point. Keep the small movement within each supported stretch.
    original_z=feet[:,:,2]
    centre_z=np.median(original_z[a:b,side])
    target_z=original_z.copy()
    target_z[a:b,side]=centre_z
    fixed=~(free|anchored)
    idx=np.arange(n)
    # Each row has three root variables and two potential ankle displacements.
    # The final unknown is the common depth of the planted foot.
    m=5*n+1
    indices=(idx[:,None]*5+np.arange(3)).ravel()
    root_j=sparse.csr_matrix((np.ones(n*3),(np.arange(n*3),indices)),shape=(n*3,m))
    foot_idx=(idx[:,None]*5+np.array([3,4])).ravel()
    foot_idx[anchored.ravel()]=m-1
    depth_j=sparse.csr_matrix(((~fixed).ravel().astype(float),(np.arange(n*2),foot_idx)),shape=(n*2,m))
    # Stay on the actual calibrated plane in camera space.
    rays=feet/original_z[:,:,None]
    rays[:,:,1]=-(rays[:,:,0]*up[0]+up[2])/up[1]
    feet_j=blocks(rays[:,:,:,None])@depth_j
    target=feet+rays*(target_z-original_z)[:,:,None]
    initial=np.zeros(m)
    desired=np.clip(residual,-.45,.45)
    desired[~valid]=0.
    ray=root[:,:2]/root[:,2:]
    cross=np.broadcast_to(np.eye(2,3),(n,2,3)).copy()
    cross[:,:,2]=-ray
    image_j=blocks(cross)@root_j
    hip_j=root_j[(np.repeat(idx,2)[:,None]*3+np.arange(3)).ravel()]
    radial_j=hip_j-feet_j
    d2,d3=differences(n,3,2),differences(n,3,3)
    fd2,fd3=differences(n,6,2),differences(n,6,3)
    dz=differences(n,2,1)
    var=np.column_stack((np.tile(active[:,None],(1,3)),free)).ravel()
    choose=np.r_[var,True]
    evidence=np.zeros_like(anchored,dtype=float)
    if native is not None and 'transforms' in native:
        raw=native['transforms'][:,:,:3,3].astype(float)
        free_span=length(raw[:,[68,73]]-raw[:,[70,75]])
        _,evidence[:,side]=pivot_bend(native,side,anchored[:,side],raw[:,68+side*5],
                                       raw[:,70+side*5],xy,scores,alt,focal,center,fps)
    observed=evidence>0.
    # Active reach constraints change during the early steps. Stop on the
    # physical size of the correction, including depth and the free foot.
    for iteration in range(72):
        delta=(root_j@initial).reshape(n,3)
        updated=target+(feet_j@initial).reshape(n,2,3)
        newroot=root+delta
        diff=hips+delta[:,None]-updated
        dist=length(diff)
        eq=Equations(m)
        eq.add(delta,root_j,np.array([.16,.28,.19]))
        eq.add(delta[:,:2]-delta[:,2:]*ray-desired,image_j,np.where(valid,.019,.24)[:,None])
        eq.add(np.diff(newroot,n=2,axis=0),d2@root_j,.006*rate**2)
        eq.add(np.diff(newroot,n=3,axis=0),d3@root_j,.0033*rate**3)
        eq.add(updated-feet,feet_j,np.where(anchored,.59,.125)[:,:,None])
        eq.add(np.diff(updated[:,:,2],axis=0),dz@depth_j,.067*rate)
        eq.add(np.diff(updated,n=2,axis=0),fd2@feet_j,.023*rate**2)
        eq.add(np.diff(updated,n=3,axis=0),fd3@feet_j,.013*rate**3)
        radial=blocks((diff/np.maximum(dist[:,:,None],.01))[:,:,None,:])@radial_j
        if observed.any():
            eq.add((dist-free_span)[observed],radial[observed.ravel()],.019/np.sqrt(evidence[observed]))
        for margin,tolerance in ((.020,.008),(.009,.00036)):
            over=dist-length_max+margin
            bad=(over>0.)&active[:,None]
            if bad.any():
                eq.add(over[bad],radial[bad.ravel()],tolerance)
        inc=eq.step(choose,1.,flat=True)
        if not np.isfinite(inc).all():
            return None
        initial+=.82*inc
        if abs(inc).max()<1.e-5:
            break
    else:
        return None
    delta=(root_j@initial).reshape(n,3)
    updated=target+(feet_j@initial).reshape(n,2,3)
    diff=hips+delta[:,None]-updated
    if (np.any(length(diff)[active]>length_max[active]-.001) or
            length(delta).max()>.57 or abs(updated[:,:,2]-original_z).max()>.96):
        return None
    mismatch=length(delta[:,:2]-delta[:,2:]*ray-desired)
    mask=active&valid
    if mismatch[mask].mean()>.75*length(desired[mask]).mean():
        return None
    return delta,updated,anchored,active


def rebuild_pivot(poses,world,native,solution,xy,scores,alt,focal,center,*,fps=None):
    """Rigid IK on the corrected stance. Keep ankle and toe orientations."""
    delta,feet,anchored,active=solution
    changed=poses.copy()
    x=world[...,:3,3]
    # Changing sides of the swivel axis merely to fit an uncertain pixel
    # can produce an apparently straight but backwards-flexing leg.
    samples=np.linspace(-1.05,1.05,65)
    for side in range(2):
        a,b,c=np.arange(68,71)+5*side
        key=13+side
        prior=None
        if fps is not None and anchored[:,side].any():
            prior=pivot_bend(native,side,anchored[:,side],x[:,a]+delta,feet[:,side],
                             xy,scores,alt,focal,center,fps)
        previous=None
        for i in np.flatnonzero(active):
            hip=x[i,a]+delta[i]
            knee=x[i,b]+delta[i]
            ankle=x[i,c]+delta[i]
            target=feet[i,side]
            upper,lower,new,actual,pole=two_bone(hip,knee,ankle,target,
                                               world[i,a,:3,:3],world[i,b,:3,:3])
            if length(actual-target)>1.e-5:
                return None
            # Once the old monocular triangle no longer fits, solve the
            # remaining swivel on the exact two-bone circle. Favour the
            # transported pole if the two image detections disagree.
            axis=(target-hip)/length(target-hip)
            middle=hip+axis*np.dot(new-hip,axis)
            radius=length(new-middle)
            alt_k=alt[i,key-2]
            measured=xy[i,key]
            if (scores[i,key]>2. and alt_k[2]>.36 and
                    length(alt_k[:2]-measured)*knee[2]/focal<.10 and radius>.01):
                positions=middle+radius*(pole*np.cos(samples[:,None])+np.cross(axis,pole)*np.sin(samples[:,None]))
                err=length(project(positions,focal,center)-.5*(measured+alt_k[:2]))*knee[2]/focal
                cost=(err/.026)**2+(samples/.54)**2
                if previous is not None:
                    cost+=.35*(length(positions-previous)/.063)**2
                candidate=positions[np.argmin(cost)]
                new=candidate
            if prior is not None and prior[1][i]:
                new=planted_knee(middle,radius,axis,new,prior[0][i],prior[1][i],
                                 .5*(measured+alt_k[:2]),focal,center)
            # Carry the flexion plane as well as the two edge directions.
            # Independent shortest-arc rotations can reverse the local hinge.
            def plane(u,v):
                lead=u/length(u)
                normal=np.cross(lead,v)
                normal=normal/length(normal)
                return np.column_stack((lead,normal,np.cross(lead,normal)))
            old_u,old_v=knee-hip,ankle-knee
            new_u,new_v=new-hip,target-new
            if min(length(np.cross(old_u,old_v)),length(np.cross(new_u,new_v)))>1.e-5:
                upper=plane(new_u,new_v)@plane(old_u,old_v).T@world[i,a,:3,:3]
                lower=plane(new_v,new_u)@plane(old_v,old_u).T@world[i,b,:3,:3]
            previous=new
            parent=world[i,1,:3,:3]
            for j,r in ((a,upper),(b,lower),(c,world[i,c,:3,:3])):
                changed[i,j-1]=native['orient_parent_t'][j].T@parent.T@r@native['orient'][j].T
                parent=r
    return changed
