"""Reconcile transient lower-limb identities against motion in consecutive images."""
import cv2
import numpy as np


def transport(source, target, points):
    p = points.astype('float32').reshape(-1,1,2)
    opts = dict(winSize=(17,17),maxLevel=3)
    end, ok, error = cv2.calcOpticalFlowPyrLK(source,target,p,None,**opts)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(target,source,end,None,**opts)
    valid = (ok[:,0]>0) & (reverse[:,0]>0) & (error[:,0]<23)
    valid &= np.linalg.norm((back-p)[:,0],axis=-1) < 1.5
    return end.reshape(points.shape),valid.reshape(points.shape[:-1])


def swaps(track, images, scale, fps):
    """Accept a temporary side exchange only when both boundaries favour it."""
    boundaries=[]
    for i in range(1,len(track)):
        old,new=track[i-1],track[i]
        # A legitimate crossing stays continuous across exposures.
        if np.linalg.norm(old-new,axis=-1).mean() < .085*scale:
            continue
        forward,fv=transport(images[i-1],images[i],old)
        backward,bv=transport(images[i],images[i-1],new)
        evidence=[]
        for expect,actual,valid in ((forward,new,fv),(backward,old,bv)):
            if valid.any() and valid[:,1].any():
                keep=np.linalg.norm(expect-actual,axis=-1)
                exchange=np.linalg.norm(expect-actual[::-1],axis=-1)
                evidence.append(np.average((keep-exchange)[valid],weights=np.broadcast_to([1.,3.],valid.shape)[valid]))
        if evidence and min(evidence)>.055*scale and np.mean(evidence)>.082*scale:
            boundaries.append(i)
    windows=[]
    k=0
    while k+1 < len(boundaries):
        a,b=boundaries[k:k+2]
        if b-a <= max(3,round(.26*fps)):
            windows.append((a,b))
            k+=2
        else:
            k+=1
    return windows


def bridge_points(track, images, scale):
    """Bridge one to three bad points only if independent pixel paths meet."""
    result=track.copy()
    marked=np.zeros(track.shape[:-1],bool)
    for duration in (1,2,3):
        for start in range(1,len(track)-duration):
            end=start+duration
            if marked[start-1:end+1].any():
                continue
            before,after=result[start-1],result[end]
            interp=np.linspace(before,after,duration+2)[1:-1]
            raw=result[start:end]
            suspicious=np.linalg.norm(raw-interp,axis=-1).max(0)>.135*scale
            if not suspicious.any():
                continue
            estimates=[]
            for j in range(start,end):
                f,v=transport(images[start-1],images[j],before)
                b,w=transport(images[end],images[j],after)
                agree=v&w&(np.linalg.norm(f-b,axis=-1)<.060*scale)
                estimates.append(((f+b)/2,agree))
            path=np.stack([z[0] for z in estimates])
            valid=np.stack([z[1] for z in estimates]).all(0)
            take=suspicious&valid&(np.linalg.norm(path-interp,axis=-1).max(0)<.085*scale)
            if take.any():
                result[start:end]=np.where(take[None,...,None],path,raw)
                marked[start:end]|=take
    return result,marked
