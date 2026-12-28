"""Screen for camera movement using background tracks outside the selected actor."""

import cv2
import numpy as np


def audit(manifest, observations):
    if len(observations)<12:
        return dict(status='unknown',pairs=0)
    source = cv2.VideoCapture(manifest['source'])
    fps = manifest['fps']
    stride = max(3,round(.21*fps))
    samples = list(range(0,len(observations),stride))
    if samples[-1] < len(observations)-3:
        samples.append(len(observations)-1)
    scale = min(1.,640/manifest['image_size'][0])
    previous = None
    movement = []
    cumulative = np.eye(3)
    trajectory = []
    try:
        for index in samples:
            row = observations[index]
            source.set(cv2.CAP_PROP_POS_FRAMES,row['frame'])
            ok,image = source.read()
            if not ok:
                previous = None
                continue
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            if scale<1.:
                gray = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            xy = np.asarray(row['xy'][:23])*scale
            scores = np.asarray(row['scores'][:23])
            visible = xy[scores>2.5]
            mask = np.full(gray.shape,255,dtype=np.uint8)
            if len(visible)<10:
                previous = None
                continue
            cv2.fillConvexPoly(mask,cv2.convexHull(visible.astype(np.int32)),0)
            margin = max(9,round(.045*gray.shape[0]))
            mask = cv2.erode(mask,np.ones((margin,margin),dtype=np.uint8))
            height,width = gray.shape
            center = np.array([width/2,height/2])
            if previous is not None:
                old,old_mask = previous
                affine = background_step(old,gray,old_mask & mask,width,height)
                if affine is not None:
                    shift = np.linalg.norm(affine[:2,:2]@center+affine[:2,2]-center)
                    roll = abs(np.arctan2(affine[1,0],affine[0,0]))*height*.35
                    zoom = abs(1.-np.linalg.norm(affine[:2,0]))*height*.45
                    movement.append(max(shift,roll,zoom)/width)
                    cumulative = affine@cumulative
                    trajectory.append(cumulative.copy())
            previous = gray,mask
    finally:
        source.release()
    if len(movement)<max(3,len(samples)//2):
        return dict(status='unknown',pairs=len(movement))
    probes = np.array([[.18*width,.22*height,1.],[.82*width,.22*height,1.],
                       [.18*width,.78*height,1.],[.82*width,.78*height,1.]])
    path = np.asarray(trajectory)@probes.T
    extent = np.linalg.norm(path[:,:2]-probes.T[:2],axis=1).max()/width
    sustained = np.mean(np.asarray(movement)>.0035)
    camera_moves = sustained>=.43 and extent>.023
    return dict(status='moving' if camera_moves else 'stationary',pairs=len(movement),
                median_step_fraction=float(np.median(movement)),
                max_travel_fraction=float(extent))


def background_step(old, gray, mask, width, height):
    seeds = cv2.goodFeaturesToTrack(old,480,.012,8,mask=mask)
    if seeds is None or len(seeds)<24:
        return None
    settings = dict(winSize=(23,23),maxLevel=3)
    forward,status,error = cv2.calcOpticalFlowPyrLK(old,gray,seeds,None,**settings)
    if forward is None:
        return None
    back,confirmed,_ = cv2.calcOpticalFlowPyrLK(gray,old,forward,None,**settings)
    if back is None:
        return None
    valid = (status[:,0]>0)&(confirmed[:,0]>0)&(error[:,0]<22)
    valid &= np.linalg.norm(back[:,0]-seeds[:,0],axis=1)<.85
    a,b = seeds[valid,0],forward[valid,0]
    if len(a)<24:
        return None
    affine,inliers = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,
                                               ransacReprojThreshold=1.35,maxIters=2000)
    if affine is None or inliers.sum()<max(20,.66*len(a)):
        return None
    cells = np.floor(a[inliers[:,0]>0]/[width/4,height/3]).astype(int)
    if len(np.unique(cells,axis=0))<5 or np.ptp(cells,axis=0).min()<1:
        return None
    return np.vstack((affine,[0.,0.,1.]))
