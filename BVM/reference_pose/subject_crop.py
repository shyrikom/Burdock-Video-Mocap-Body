"""Confirm the extent of a tracked performer from visible ankle patches."""

import cv2
import numpy as np


def crop_patch(image, point, radius):
    x,y = point
    if min(x,y)<radius or x+radius>=image.shape[1] or y+radius>=image.shape[0]:
        return None
    return image[y-radius:y+radius+1,x-radius:x+radius+1]


def foot_anchor(box, ankles, image):
    radius = int(np.clip(round(.035*box[2]),8,24))
    centers = np.rint(ankles).astype(int)
    if np.linalg.norm(centers[0]-centers[1])<4*radius:
        return None
    patches = [crop_patch(image, point, radius) for point in centers]
    if any(p is None or p.std(axis=(0,1)).max()<12 for p in patches):
        return None
    return box.copy(),centers,[p.copy() for p in patches],radius


def recover_extent(anchor, candidate, image):
    """Rescue a collapsed box only while both of its old ankles still match."""
    if anchor is None:
        return None
    box,centers,templates,radius = anchor
    if candidate is not None:
        if candidate[2]>=.82*box[2] or np.linalg.norm(candidate[:2]-box[:2])>.34*box[2]:
            return None
    search = radius+int(np.clip(round(.09*box[2]),8,34))
    shifts = []
    for point,template in zip(centers,templates):
        span = crop_patch(image,point,search)
        if span is None:
            return None
        scores = cv2.matchTemplate(span,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,peak = cv2.minMaxLoc(scores)
        if score<.85:
            return None
        shifts.append(np.asarray(peak)-search+radius)
    if np.linalg.norm(shifts[0]-shifts[1])>.07*box[2]:
        return None
    return box+np.r_[np.mean(shifts,axis=0),0.]
