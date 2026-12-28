"""Reconstruct an interrupted plant when the pixel tracks contradict a lost foot."""
import numpy as np

from reference_pose.automatic_support import runs
from reference_pose.motion_path import exp_rotation,log_rotation
from reference_pose.path_support import length


def still_shoe(secondary,xy,scores,side,keys,scale):
    """A still toe alone is insufficient: require heel and ankle agreement too."""
    ids=np.array([15+side,17+3*side,19+3*side])
    samples=secondary[keys][:,ids-2]
    good=samples[:,:,2].min(1)>.36
    if good.mean()<.8 or not (good[0] and good[-1]):
        return False
    points=samples[:,:,:2]
    centre=np.median(points[good],axis=0)
    err=length(points[good]-centre)*scale
    if np.quantile(err,.94)>.039 or err.max()>.067:
        return False
    primary=xy[keys][:,ids]
    confirmed=(length(primary-centre)*scale<.065).all(1)&(scores[keys][:,ids].min(1)>2.)
    if not (confirmed[:2].any() and confirmed[-2:].any() and confirmed.mean()>=.43):
        return False
    # A detector can temporarily return the other leg. A real lift marked
    # by a separate, high-confidence shoe track must be left alone.
    other=secondary[keys,13+(1-side),:2]
    separate=length(primary[:,0]-other)*scale>.14
    raised=(primary[:,0,1]-centre[0,1])*scale<-.070
    if np.any(separate & raised & (scores[keys,ids[0]]>3.5)):
        return False
    return True


def broken_plants(world,state,side,xy,scores,secondary,focal,fps,heights):
    """Both surrounding flat holds and both image sources are required.

    Return exclusive stop indices. An arm load, step, continuous heel rise,
    unsupported landing or deliberate slide must not create a new lock.
    """
    if secondary is None or xy is None or xy.shape[1]<23 or secondary.shape[1]<21:
        return []
    ankle=70+5*side
    base=world[:,ankle,:3,3]
    full=[(lo,hi) for lo,hi in runs(state[:,side]==3) if hi-lo>=max(3,round(fps*.10))]
    result=[]
    for (_,start),(stop,_) in zip(full,full[1:]):
        if not max(2,round(fps*.05))<=stop-start<=round(fps*.56):
            continue
        if np.any(state[start:stop,side]==3) or heights[start:stop,side].max()>.096:
            continue
        left,right=start-1,stop
        close=length(base[left]-base[right])
        angle=length(log_rotation(world[right,ankle,:3,:3]@world[left,ankle,:3,:3].T))
        if close>.10 or angle>np.deg2rad(34.):
            continue
        space=np.arange(left,right+1)
        scale=np.median(base[space,2])/focal
        if not still_shoe(secondary,xy,scores,side,space,scale):
            continue
        expected=np.linspace(base[left],base[right],len(space))
        if length(base[space]-expected).max()<.048:
            continue
        result.append((start,stop))
    return result


def apply_plants(path,poses,ankle,intervals):
    """Join two observed anchors in pose space, retaining both endpoints."""
    restored=np.zeros(path.n,bool)
    for start,stop in intervals:
        a,b=start-1,stop
        ids=np.arange(start,stop)
        t=(ids-a)/(b-a)
        t=(t*t*(3.-2.*t))[:,None]
        start_pos,end_pos=path.target[[a,b],1]
        goal=start_pos+(end_pos-start_pos)*t
        reach=length(path.dirs[ids,:2]).sum(1)
        if np.any(length(path.start[ids]-goal)>reach-.001):
            continue
        def bridge(rot):
            return exp_rotation(t*log_rotation(rot[b]@rot[a].T))@rot[a]
        rotation=bridge(path.initial[:,2])
        path.initial[ids,2]=rotation
        poses[ids,ankle]=bridge(poses[:,ankle])
        path.target[ids,1]=goal
        path.target[ids,2]=goal+(rotation@path.dirs[ids,2,:,None])[:,:,0]
        restored[ids]=True
    return restored
