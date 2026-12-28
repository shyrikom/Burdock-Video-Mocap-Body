"""Estimate a moving camera from tracks on a single visible floor plane."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def measure(manifest,rows,normal,plane):
    first,last = manifest['frames']
    if len(rows)<8 or [r['frame'] for r in rows]!=list(range(first,last+1)):
        return None
    video = cv2.VideoCapture(manifest['source'])
    width,height = manifest['image_size']
    video.set(cv2.CAP_PROP_POS_FRAMES,first)
    images,masks = [],[]
    try:
        for row in rows:
            ok,bgr = video.read()
            if not ok:
                return None
            images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY))
            mask = np.zeros((height,width),np.uint8)
            mask[round(.71*height):,:round(.27*width)] = 255
            mask[round(.64*height):,round(.70*width):] = 255
            xy,scores = np.asarray(row['xy'][:23]),np.asarray(row['scores'][:23])
            visible = xy[scores>2.5]
            if len(visible)<12:
                return None
            cv2.fillConvexPoly(mask,cv2.convexHull(visible.astype(np.int32)),0)
            masks.append(cv2.erode(mask,np.ones((9,9),np.uint8)))
    finally:
        video.release()
    steps,heldout = floor_tracks(images,masks,width,height)
    if steps is None:
        return None
    transform = np.eye(3)
    homographies = [transform.copy()]
    for step in steps:
        transform = step@transform
        homographies.append(transform)
    homographies = np.stack(homographies)
    focal = manifest['focal_px']
    center = np.asarray([width,height])*.5
    pixels = np.stack(np.meshgrid(np.linspace(.08*width,.92*width,9),np.linspace(.72*height,.94*height,6)),axis=-1).reshape(-1,2)
    rays = np.column_stack(((pixels-center)/focal,np.ones(len(pixels))))
    lengths = rays@normal
    if np.any(abs(lengths)<.025) or np.any(plane/lengths<=0):
        return None
    ground = rays*(plane/lengths)[:,None]
    pixels_h = np.column_stack((pixels,np.ones(len(pixels))))
    rotations,translations = [np.eye(3)],[np.zeros(3)]
    prev = np.zeros(6)
    motion_span = 0.
    for transform in homographies[1:]:
        projected = pixels_h@transform.T
        observed = projected[:,:2]/projected[:,2:]
        motion_span = max(motion_span,np.linalg.norm(observed-pixels,axis=1).mean())

        def residual(x):
            changed = ground@Rotation.from_rotvec(x[:3]).as_matrix().T+x[3:]
            image = changed[:,:2]/changed[:,2:]*focal+center
            return np.r_[(image-observed).ravel(),(x-prev)*np.array([8,8,8,4,4,4])]

        fit = least_squares(residual,prev,loss='soft_l1',f_scale=2.,max_nfev=50)
        if (np.linalg.norm(fit.x[:3]-prev[:3])>.09
                or np.linalg.norm(fit.x[3:]-prev[3:])>.15):
            return None
        prev = fit.x
        rotations.append(Rotation.from_rotvec(prev[:3]).as_matrix())
        translations.append(prev[3:].copy())
    if motion_span<.025*width:
        return None
    R,t = np.stack(rotations),np.stack(translations)
    origin = -np.einsum('nij,nj->ni',R.transpose(0,2,1),t)
    errors,baseline = [],[]
    for i,(before,after) in enumerate(heldout):
        ray = np.column_stack(((before-center)/focal,np.ones(len(before))))@R[i]
        xyz = origin[i]+ray*((plane-origin[i]@normal)/(ray@normal))[:,None]
        projected = xyz@R[i+1].T+t[i+1]
        if np.any(projected[:,2]<.1):
            return None
        image = projected[:,:2]/projected[:,2:]*focal+center
        errors.extend(np.linalg.norm(image-after,axis=1))
        baseline.extend(np.linalg.norm(before-after,axis=1))
    p90 = np.quantile(errors,.90)
    if p90>max(2.2,.0027*width) or p90>.66*np.quantile(baseline,.90):
        return None
    return dict(source_frames=np.arange(first,last+1),to_common=R.transpose(0,2,1),origin=origin,
                homographies=homographies,heldout_p90_px=float(p90),
                heldout_p90_before_px=float(np.quantile(baseline,.90)))


def floor_tracks(images,masks,width,height):
    steps,heldout = [],[]
    options = dict(winSize=(25,25),maxLevel=3)
    for i,(first,second) in enumerate(zip(images[:-1],images[1:])):
        seeds = cv2.goodFeaturesToTrack(first,500,.002,12,mask=masks[i]&masks[i+1])
        if seeds is None or len(seeds)<48:
            return None,[]
        forward,ok,_ = cv2.calcOpticalFlowPyrLK(first,second,seeds,None,**options)
        if forward is None:
            return None,[]
        back,confirmed,_ = cv2.calcOpticalFlowPyrLK(second,first,forward,None,**options)
        if back is None:
            return None,[]
        keep = (ok[:,0]>0)&(confirmed[:,0]>0)&(np.linalg.norm((back-seeds)[:,0],axis=1)<.8)
        a,b = seeds[keep,0],forward[keep,0]
        cells = np.floor(a/[max(18,width/20),max(18,height/12)]).astype(int)
        validation = (cells.sum(1)+i)%4==0
        if validation.sum()<12 or (~validation).sum()<30:
            return None,[]
        transform,inliers = cv2.findHomography(a[~validation],b[~validation],cv2.RANSAC,1.45)
        if transform is None or inliers.mean()<.80:
            return None,[]
        span = np.ptp(a[~validation][inliers[:,0]>0],axis=0)
        if np.any(span<np.array([.52*width,.13*height])):
            return None,[]
        steps.append(transform)
        heldout.append((a[validation],b[validation]))
    return steps,heldout
