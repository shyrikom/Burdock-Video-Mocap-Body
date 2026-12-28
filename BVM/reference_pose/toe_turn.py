"""Recover yaw about a stationary forefoot from the visible shoe and native foot."""
import numpy as np
from scipy.spatial.transform import Rotation


def continuous_path(cost,transition,boundary=0.):
    """Least-cost sequence including optional costs at both clip boundaries."""
    values=cost[0]+boundary
    parents=[]
    for row in cost[1:]:
        candidates=values[:,None]+transition
        parents.append(candidates.argmin(0))
        values=row+candidates.min(0)
    path=[(values+boundary).argmin()]
    for parent in reversed(parents):
        path.append(parent[path[-1]])
    return np.asarray(path[::-1])


def fit(pivot, neutral, offset, heel, tip, normal, foot_rotations, observations,
        reliable, focal, center, ankle_image):
    # Compare the heel-to-tip vector (independent of the ankle landmark) in
    # the original stabilized image. Limit ambiguities with the native yaw.
    def projected(points):
        return points[...,:2]*focal/points[...,2:]+center
    angles=np.deg2rad(np.arange(-105.,106.,3.))
    rotations=Rotation.from_rotvec(angles[:,None]*normal).as_matrix()
    heel_local=neutral@(heel-offset)
    tip_local=neutral@tip
    vectors=projected(pivot+rotations@tip_local)-projected(pivot+rotations@heel_local)
    if (not reliable.all() or not np.isfinite(observations).all() or
            not np.isfinite(ankle_image).all() or np.min(np.linalg.norm(observations,axis=1))<3):
        return None
    error=np.linalg.norm(observations[:,None]-vectors[None],axis=2)
    direction=neutral@offset
    captured=foot_rotations@offset
    yaw=np.arctan2(np.cross(direction,captured)@normal,
                   captured@direction-(captured@normal)*(direction@normal))
    # Score the observed ankle, too. Twisting only the toe leaves the
    # ankle pointing in its old direction while the dancer rotates.
    twists=Rotation.from_rotvec(-yaw[:,None]*normal).as_matrix()
    ankle_offsets=rotations[None]@(twists@captured[...,None])[:,None]
    ankle_error=np.linalg.norm(projected(pivot-ankle_offsets[...,0])-ankle_image[:,None],axis=2)
    cost=error+.7*ankle_error+.07*np.median(np.linalg.norm(observations,axis=1))*abs(angles[None]-yaw[:,None])
    # Choose one continuous branch through foreshortened and side-on views.
    transition=(np.rad2deg(angles[:,None]-angles[None,:])/12.)**2
    path=continuous_path(cost,transition)
    base=error[:,len(angles)//2].mean()
    if np.ptp(angles[path])<np.deg2rad(12) or error[np.arange(len(path)),path].mean()>base-.8:
        return None
    return rotations[path],rotations[path]@twists@foot_rotations


def fit_knee_poles(poses,translation,native,state,xy,scores,focal,center,fps):
    """Use the visible knee to resolve bend direction around the planted ankle."""
    from .automatic_support import runs
    from .grip import world_fk,set_world
    from .contact import between
    world=np.array([world_fk(p,t,native) for p,t in zip(poses,translation)])
    grid=np.deg2rad(np.arange(-42.,43.,2.))
    transition=(np.rad2deg(grid[:,None]-grid[None,:])/(7.*30./fps))**2
    zero=len(grid)//2
    for side,(h,k,a,toe) in enumerate(((68,69,70,71),(73,74,75,76))):
        for lo,hi in runs(state[:,side]==1):
            if hi-lo<max(6,round(.35*fps)):
                continue
            segment=world[lo:hi]
            hip,knee,ankle=segment[:,h,:3,3],segment[:,k,:3,3],segment[:,a,:3,3]
            axis=ankle-hip
            axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1.e-8)
            bends=Rotation.from_rotvec((axis[:,None]*grid[None,:,None]).reshape(-1,3)).as_matrix().reshape(len(axis),-1,3,3)
            candidates=hip[:,None]+(bends@(knee-hip)[:,None,:,None])[...,0]
            uv=candidates[...,:2]/candidates[...,2:]*focal+center
            error=np.linalg.norm(uv-xy[lo:hi,13+side,None],axis=2)
            valid=(scores[lo:hi,13+side]>3.6)&np.isfinite(error).all(1)
            if valid.sum()<.7*len(axis):
                continue
            # Independently observed pole direction, with finite entry and
            # exit velocities. An uncertain knee gets no image attraction.
            cost=np.where(valid[:,None],np.minimum(error,40),0.)+.0012*np.rad2deg(grid)**2
            for i,angle in enumerate(continuous_path(cost,transition,transition[zero])):
                if angle==zero:
                    continue
                frame=lo+i
                target=candidates[i,angle]
                delta=(between(knee[i]-hip[i],target-hip[i]),
                       between(ankle[i]-knee[i],ankle[i]-target))
                rotations=[delta[0]@segment[i,h,:3,:3],delta[1]@segment[i,k,:3,:3],
                           segment[i,a,:3,:3],segment[i,toe,:3,:3]]
                for joint,rotation in zip((h,k,a,toe),rotations):
                    updated=world_fk(poses[frame],translation[frame],native)
                    set_world(poses[frame],updated,joint,rotation,native)
