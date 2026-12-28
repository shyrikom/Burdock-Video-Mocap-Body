"""Estimate the floor from separate, visually stationary palm and toe patches."""

import numpy as np

from .automatic_support import runs, smooth
from .resting_body import unit


def quiet_patches(points, scores, visible, fps, size):
    center = points.mean(1)
    velocity = np.linalg.norm(np.gradient(smooth(center,fps,.11),axis=0),axis=1)*fps
    valid = visible & (scores.min(1)>2.65) & np.isfinite(center).all(1)
    for lo,hi in runs(valid & (velocity<.42*size)):
        if hi-lo<max(5,round(.18*fps)):
            continue
        scatter = np.linalg.norm(center[lo:hi]-np.median(center[lo:hi],axis=0),axis=1)
        if np.quantile(scatter,.9)<.028*size:
            yield lo,hi


def estimate(world, seed, weights, names, foot_proxies, xy, scores, fps, leg_length):
    """Use moving footprints only when all four support regions corroborate a plane."""
    up = np.array([0.,-1.,0.])
    torso = world[:,4,:3,3]-world[:,1,:3,3]
    horizontal = abs(unit(torso)@up)<.53
    size = np.median(np.linalg.norm(xy[:,5:7].mean(1)-xy[:,11:13].mean(1),axis=1))
    if len(xy)<max(18,round(.70*fps)) or not np.isfinite(size) or size<35 or horizontal.mean()<.82:
        return None
    patches, labels = [], []
    for side, label in enumerate(('Left','Right')):
        wrist = (15,43)[side]
        mcp = (91,112)[side]+np.array([0,5,9,13,17])
        columns = [j for j,name in enumerate(names) if name==label+'Hand'
                   or (name.startswith(label+'Hand') and name.endswith('1'))]
        palm = seed[weights[:,columns].sum(1)>.65]
        if len(palm)<16:
            return None
        local = (palm-world[0,wrist,:3,3])@world[0,wrist,:3,:3]
        palm = local@world[:,wrist,:3,:3].transpose(0,2,1)+world[:,wrist,None,:3,3]
        down = xy[:,9+side,1]-xy[:,5+side,1] > .28*size
        for lo,hi in quiet_patches(xy[:,mcp],scores[:,mcp],horizontal & down,fps,size):
            patches.append(palm[lo:hi])
            labels.append(('palm',side,lo,hi))

        toe = (71,76)[side]
        ids = (17,20)[side]+np.arange(2)
        local = foot_proxies[side][1]
        if len(local)<8:
            return None
        tip = local@world[:,toe,:3,:3].transpose(0,2,1)+world[:,toe,None,:3,3]
        down = xy[:,ids,1].mean(1)>xy[:,11+side,1]+.13*size
        for lo,hi in quiet_patches(xy[:,ids],scores[:,ids],horizontal & down,fps,size):
            patches.append(tip[lo:hi])
            labels.append(('toe',side,lo,hi))
    if len({(part,side) for part,side,_,_ in labels})!=4 or len(patches)<6:
        return None
    kind = np.array([part=='palm' for part,_,_,_ in labels])
    if np.count_nonzero(kind)<3:
        return None

    def lowest(patch, normal):
        elevation = patch@normal
        cut = np.quantile(elevation,.12,axis=1)
        samples = [np.median(v[level<=limit],axis=0) for v,level,limit in zip(patch,elevation,cut)]
        return np.median(samples,axis=0)

    normal = up
    for _ in range(3):
        points = np.array([lowest(p,normal) for p in patches])
        center = np.median(points,axis=0)
        for _ in range(3):
            distance = abs((points-center)@normal)
            reliability = np.minimum(1.,.038*leg_length/np.maximum(distance,1.e-5))
            # One toe repeatedly tracked at the same spot cannot outvote both palms.
            reliability *= np.where(kind,len(points)/(2*kind.sum()),len(points)/(2*(~kind).sum()))
            center = np.average(points,axis=0,weights=reliability)
            _,width,axes = np.linalg.svd((points-center)*reliability[:,None]**.5,full_matrices=False)
            normal = axes[-1]*-np.sign(axes[-1,1])
    if width[1]<.28*leg_length or normal[1]>-.89 or abs(normal[0])>.20 or abs(normal[2])>.40:
        return None
    height = float(np.median(points@normal))
    error = abs(points@normal-height)
    if np.quantile(error[kind],.85)>.036*leg_length or np.quantile(error[~kind],.80)>.040*leg_length:
        return None
    if abs(np.median(points[kind]@normal)-np.median(points[~kind]@normal))>.025*leg_length:
        return None
    return normal,height,dict(method='stationary_palms_and_toes',
                              median_error_mm=float(1000*np.median(error)),
                              anchors=[dict(part=part,side=side,start=int(lo),end=int(hi-1))
                                       for part,side,lo,hi in labels])
