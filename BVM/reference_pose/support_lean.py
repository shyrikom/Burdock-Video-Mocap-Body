"""Recover visible trunk inclination within inferred landing and stance exchanges."""
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .apply_reach import apply_reach
from .contact import between
from .grip import set_world, world_fk


def estimate(points, pivot, xy, scores, windows, focal, fps, center, arms):
    """The order is left/right hip followed by left/right shoulder, in camera metres."""
    project = lambda p: p[..., :2]/p[..., 2:]*focal+center
    def angle(image):
        line = image[:, 2:].mean(1)-image[:, :2].mean(1)
        return np.arctan2(line[:,0], -line[:,1])
    wrap = lambda x: np.arctan2(np.sin(x),np.cos(x))
    unit = lambda v: v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-9)
    direction = unit(points[:,2:].mean(1)-points[:,:2].mean(1))
    ray = unit(pivot)
    axis = unit(ray-direction*(ray*direction).sum(1,keepdims=True))
    span = np.linalg.norm(xy[:,2:].mean(1)-xy[:,:2].mean(1),axis=1)
    width = np.linalg.norm(xy[:,2]-xy[:,3],axis=1)
    valid = np.isfinite(xy).all((1,2)) & np.isfinite(scores).all(1)
    weight = np.where(valid,np.clip((scores.min(1)-1.5)/3,0,1),0.)
    weight *= np.clip(np.nan_to_num(span)/50,0,1)*np.clip(np.nan_to_num(width)/25,.2,1.)
    desired = np.where(valid,angle(xy),angle(project(points)))
    active = np.zeros(len(points),bool)
    for first,end in windows:
        active[first:end]=True
    result = np.zeros((len(points),3))
    for first,end in np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2):
        size=end-first
        if size<4:continue
        sl=slice(first,end)
        edge=np.minimum(np.arange(size),np.arange(size)[::-1])
        blend=np.clip(edge/(.15*fps),0,1)
        blend=blend**2*(3-2*blend)
        local=points[sl].copy()
        base=project(local)
        eye=sparse.eye(size,format='csr')
        d1=eye[1:]-eye[:-1]
        d2=d1[1:]-d1[:-1]
        lag=min(size-1,max(1,round(.1*fps)))
        step=eye[lag:]+eye[:-lag]
        pattern=sparse.vstack((eye,eye,eye,abs(d1),abs(d2),sparse.kron(step,np.ones((2,1)))),format='csr')
        observed_center=np.where(valid[sl,None],xy[sl,2:].mean(1),base[:,2:].mean(1))
        baseline_error=np.linalg.norm(base[:,2:].mean(1)-observed_center,axis=1)
        reach=np.linalg.norm(arms[sl,:,0]-local[:,2:],axis=2)+np.linalg.norm(arms[sl,:,1]-arms[sl,:,0],axis=2)
        def shoulder_positions(raw):
            rot=Rotation.from_rotvec(axis[sl]*(raw*blend)[:,None])
            return pivot[sl,None]+np.einsum('tij,tkj->tki',rot.as_matrix(),local[:,2:]-pivot[sl,None])
        def bound(sign):
            low=np.zeros(size)
            high=np.full(size,np.deg2rad(14.))
            for _ in range(16):
                mid=(low+high)/2.
                dist=np.linalg.norm(shoulder_positions(sign*mid)-arms[sl,:,1],axis=2)
                good=(dist<=reach+1.e-5).all(1)
                low=np.where(good,mid,low)
                high=np.where(good,high,mid)
            return sign*np.maximum(low,1.e-9)
        def residual(raw):
            shoulders=shoulder_positions(raw)
            pred=angle(np.concatenate((base[:,:2], project(shoulders)),axis=1))
            diff=wrap(pred-desired[sl])*np.sqrt(weight[sl])/np.deg2rad(2.5)
            obs=diff/np.sqrt((np.sqrt(1+diff**2)+1)/2)
            center_error=project(shoulders).mean(1)-observed_center
            change=np.linalg.norm(center_error,axis=1)-baseline_error
            travel=(center_error[lag:]-center_error[:-lag])*np.minimum(weight[sl][lag:],weight[sl][:-lag])[:,None]/3.5
            travel/=np.sqrt((np.sqrt(1+travel**2)+1)/2)
            return np.r_[obs,np.maximum(change,0.)*np.sqrt(weight[sl])/2.5,raw/np.deg2rad(7.),d1@raw*fps/np.deg2rad(50.),
                         d2@raw*(fps/30.)**2/np.deg2rad(.9),travel.ravel()]
        angles=least_squares(residual,np.zeros(size),jac_sparsity=pattern,
                             bounds=(bound(-1),bound(1)),max_nfev=75)
        if not angles.success:raise RuntimeError(angles.message)
        result[sl]=axis[sl]*(blend*angles.x)[:,None]
    return result


def apply(params, seed, world, rotation):
    points = world[..., :3, 3]
    targets = dict(shift=np.zeros_like(rotation), rotvec=rotation,
                   knee=points[:,[69,74]], ankle=points[:,[70,75]])
    poses, translation = apply_reach(params, seed, world, targets, preserve_wrists=True)
    for i in np.flatnonzero(np.linalg.norm(rotation,axis=1)>1.e-8):
        actual = world_fk(poses[i],translation[i],seed)
        # Allow the neck to counter the trunk displacement while preserving
        # the recorded gaze. Cap the relative bend on a short neck chain.
        neck,head = actual[[5,7],:3,3]
        correction = between(head-neck,points[i,7]-neck)
        turn = Rotation.from_matrix(correction).as_rotvec()
        turn *= min(1.,np.deg2rad(12.)/max(np.linalg.norm(turn),1e-12))
        set_world(poses[i],actual,5,Rotation.from_rotvec(turn).as_matrix()@actual[5,:3,:3],seed)
        actual = world_fk(poses[i],translation[i],seed)
        set_world(poses[i],actual,7,world[i,7,:3,:3],seed)
    return poses, translation
