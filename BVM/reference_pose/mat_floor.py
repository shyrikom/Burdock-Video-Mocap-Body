"""Recover a fixed floor normal from the visible edges of a rectangular mat."""

import cv2
import numpy as np


def normal_from_edges(lines, width, height, focal):
    vanishing = np.column_stack((np.cross(lines[0],lines[2]),np.cross(lines[1],lines[3])))
    camera = [[focal,0,width/2],[0,focal,height/2],[0,0,1]]
    directions = np.linalg.solve(camera,vanishing).T
    lengths = np.linalg.norm(directions,axis=1,keepdims=True)
    if lengths.min()<1.e-9:
        return None
    a,b = directions/lengths
    orthogonality = abs(a@b)
    if orthogonality>.16:
        return None
    normal = np.cross(a,b)
    normal *= -np.sign(normal[1])/np.linalg.norm(normal)
    if normal[1]>-.79 or abs(normal[0])>.14 or normal[2]>.08:
        return None
    return normal,orthogonality


def occluded_mat_normal(image, support_pixels, focal, hips, span):
    """Fit separated straight pieces when a person covers part of a mat edge."""
    height,width = image.shape[:2]
    hue,saturation,value = cv2.cvtColor(image,cv2.COLOR_BGR2HSV).transpose(2,0,1)
    rich = (saturation>53)&(value>38)&(np.arange(height)[:,None]>hips[1]+.05*height)
    histogram = np.bincount(hue[rich],minlength=180)
    broad = sum(np.roll(histogram,offset) for offset in range(-7,8))
    if broad.max()<.014*width*height:
        return None
    distance = abs(hue.astype(np.int16)-broad.argmax())
    mask = np.uint8(rich & (np.minimum(distance,180-distance)<=13))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours,key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if not .018*width*height<area<.36*width*height:
        return None
    border = np.zeros_like(mask)
    cv2.drawContours(border,[contour],0,255,1)
    found = cv2.HoughLinesP(border,1,np.pi/360,max(15,round(.022*height)),
                            minLineLength=.067*height,maxLineGap=.020*height)
    if found is None or len(found)<4:
        return None
    endpoints = found[:,0].reshape(-1,2,2).astype(float)
    delta = endpoints[:,1]-endpoints[:,0]
    lengths = np.linalg.norm(delta,axis=1)
    directions = delta/lengths[:,None]
    primary = lengths.argmax()
    extent = lengths[primary]
    if extent<.26*width:
        return None
    axis = directions[primary]*np.sign(directions[primary,0])
    normal_2d = np.array([-axis[1],axis[0]])
    origin = endpoints[primary].mean(0)
    homogeneous = np.concatenate((endpoints,np.ones((*endpoints.shape[:2],1))),axis=2)
    lines = np.cross(homogeneous[:,0],homogeneous[:,1])
    cross = np.cross(lines[primary],lines)
    crossings = cross[:,:2]/np.where(abs(cross[:,2,None])>1.e-8,cross[:,2,None],np.inf)
    along = (crossings-origin)@axis
    agreement = abs(directions@axis)
    sides = (agreement<.985)&(abs(along)>.29*extent)&(abs(along)<.78*extent)
    left = np.flatnonzero(sides & (along<0))
    right = np.flatnonzero(sides & (along>0))
    away = (endpoints.mean(1)-origin)@normal_2d
    far = np.flatnonzero((agreement>.98)&(away<-.031*height)&(away>-.24*height)
                         &(lengths>.11*extent))
    best = None
    for l in left:
        for r in right:
            for f in far:
                edges = lines[[primary,r,f,l]]
                intersections = np.cross(edges,np.roll(edges,-1,axis=0))
                if (abs(intersections[:,2])<1.e-8).any():
                    continue
                corners = (intersections[:,:2]/intersections[:,2:]).astype(np.float32)
                if not cv2.isContourConvex(corners):
                    continue
                if not .70*area<cv2.contourArea(corners)<1.8*area:
                    continue
                if any(cv2.pointPolygonTest(corners,tuple(p),True)<-.15*span for p in support_pixels):
                    continue
                fit = normal_from_edges(edges,width,height,focal)
                if fit is None:
                    continue
                normal,error = fit
                rank = error+.06*(1.-(lengths[l]+lengths[r]+lengths[f])/extent)
                if best is None or rank<best[0]:
                    best = rank,normal
    return None if best is None else best[1]


def mat_normal(image, points, focal):
    height, width = image.shape[:2]
    hips = points[11:13].mean(0)
    shoulders = points[5:7].mean(0)
    span = np.linalg.norm(hips-shoulders)
    if span < .08*height or abs(hips[1]-shoulders[1]) > .63*span:
        return None
    if (points[[9,10,13,14],1] < max(hips[1],shoulders[1])+.17*span).any():
        return None

    hue, saturation, value = cv2.cvtColor(image,cv2.COLOR_BGR2HSV).transpose(2,0,1)
    lower = np.arange(height)[:,None] > hips[1]+.05*height
    chromatic = (saturation > 90) & (value > 38) & lower
    hist = np.bincount(hue[chromatic],minlength=180)
    if hist.max() < .012*width*height:
        return None
    difference = abs(hue.astype(np.int16)-hist.argmax())
    mask = chromatic & (np.minimum(difference,180-difference)<=10)
    mask = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours,key=cv2.contourArea)
    if not .023*width*height < cv2.contourArea(contour) < .40*width*height:
        return None
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull,True)
    corners = cv2.approxPolyDP(hull,.009*perimeter,True).reshape(-1,2)
    if len(corners) != 4:
        return None
    if any(cv2.pointPolygonTest(corners,tuple(p),True) < -.11*span
           for p in points[[9,10,13,14]].astype(float)):
        return None

    # The corners of a foam mat are usually rounded. Fit each straight
    # section independently before intersecting its direction with its mate.
    lines = []
    pixels = contour[:,0]
    for u,v in zip(corners,np.roll(corners,-1,axis=0)):
        direction = v-u
        length = np.linalg.norm(direction)
        if length < .066*height:
            return None
        direction = direction/length
        delta = pixels-u
        along = delta@direction
        across = delta@np.array([-direction[1],direction[0]])
        near = (along>.07*length)&(along<.93*length)&(abs(across)<.013*height)
        if near.sum() < 12 or np.ptp(along[near]) < .42*length:
            return None
        vx,vy,x,y = cv2.fitLine(pixels[near].astype(np.float32),cv2.DIST_L1,0,.001,.001).ravel()
        lines.append([-vy,vx,vy*x-vx*y])
    fit = normal_from_edges(lines,width,height,focal)
    return None if fit is None else fit[0]


def estimate(manifest, observations):
    report = {'method': 'rectangular_exercise_mat', 'accepted': False}
    if len(observations) < 18:
        return None,report
    capture = cv2.VideoCapture(manifest['source'])
    trials = []
    try:
        for i in np.linspace(0,len(observations)-1,12,dtype=int):
            row = observations[i]
            capture.set(cv2.CAP_PROP_POS_FRAMES,row['frame'])
            ok,image = capture.read()
            if not ok:
                continue
            points = np.asarray(row['xy'])
            normal = mat_normal(image,points,manifest['focal_px'])
            if normal is None:
                hips = points[11:13].mean(0)
                torso = hips-points[5:7].mean(0)
                span = np.linalg.norm(torso)
                lower = points[[9,10,13,14]].astype(np.float32)
                if (span>.08*len(image) and abs(torso[1])<.63*span
                        and (lower[:,1]>hips[1]+.17*span).all()):
                    normal = occluded_mat_normal(image,lower,manifest['focal_px'],hips,span)
            if normal is not None:
                trials.append((row['frame'],normal))
    finally:
        capture.release()
    if len(trials) < 8:
        return None,dict(report,fitted_frames=len(trials))
    values = np.stack([normal for _,normal in trials])
    median = np.median(values,axis=0)
    median /= np.linalg.norm(median)
    good = np.degrees(np.arccos(np.clip(values@median,-1.,1.))) < 1.7
    supported = [frame for (frame,_),keep in zip(trials,good) if keep]
    span = observations[-1]['frame']-observations[0]['frame']
    if len(supported) < 8 or supported[-1]-supported[0] < .65*span:
        return None,dict(report,fitted_frames=len(trials),consistent_frames=supported)
    mean = values[good].mean(0)
    normal = mean/np.linalg.norm(mean)
    return normal,dict(report,accepted=True,normal=normal.tolist(),consistent_frames=supported)


def kneeling_height(world, rest, seed_vertices, skin, names, xy, scores, support):
    """Anchor the plane to loaded knees when both feet rest on their insteps."""
    from .knee_floor import LEG_CHAINS, surface_patch
    from .resting_body import unit

    if np.mean((support['state']>0).all(1)) < .90:
        return None
    normal = support['ground_normal']
    floor = float(support['ground_offset'])
    leg_length = float(support['leg_length_m'])
    available = np.ones(len(world),dtype=bool)
    heights = []
    for side,(hip,knee,foot) in enumerate(LEG_CHAINS):
        label = ('Left','Right')[side]
        points = world[:,[hip,knee,foot]][:,:,:3,3]
        upper, lower = np.moveaxis(unit(np.diff(points,axis=1)),1,0)
        instep = (world[:,foot,:3,:3] @ rest[foot,:3,:3].T @ [0.,1.,0.]) @ normal < -.28
        pixel = xy[:,13+side]
        anchor = np.median(pixel,axis=0)
        available &= instep & ((upper*lower).sum(1)<.26) & (abs(lower@normal)<.32)
        available &= (np.linalg.norm(pixel-anchor,axis=1)<.068*support['body_height_px'])
        available &= scores[:,13+side]>3.2
        patch = surface_patch(seed_vertices[None],points[:1,1],skin,names,label,leg_length)
        if len(patch)<12:
            return None
        local = (seed_vertices[patch]-points[0,1]) @ world[0,knee,:3,:3]
        position = local @ world[:,knee,:3,:3].transpose(0,2,1)+points[:,1:2]
        heights.append((position@normal).min(1))
    if np.mean(available) < .70:
        return None
    levels = np.stack(heights)[:,available]
    if np.quantile(abs(levels[0]-levels[1]),.9) > .072*leg_length:
        return None
    level = float(np.quantile(levels,.25))
    return level if .025*leg_length < level-floor < .11*leg_length else None
