"""Extend an existing single-foot pivot across a short missed observation."""
import numpy as np

from reference_pose.automatic_support import runs


def candidates(xy, state, height, fps):
    events = []
    for side in (0, 1):
        for start, stop in runs(state[:,side] <= 0):
            if stop-start > max(3, round(.16*fps)) or stop == len(state):
                continue
            if np.any(state[start:stop,1-side] > 0):
                continue
            previous = max(0,start-2)
            end = min(len(state),stop+3)
            if end-stop < 2 or np.any(state[stop:end,side] <= 0):
                continue
            if start and (start < 2 or np.any(state[previous:start,side] <= 0)):
                continue
            # The opposite ankle must clearly be airborne in the image.
            ankles = xy[previous:end,[15,16],1]
            if np.median(ankles[:,side]-ankles[:,1-side]) < .13*height:
                continue
            shoe = xy[previous:end,17+3*side:20+3*side].mean(1)
            if np.ptp(shoe,axis=0).max() <= .10*height:
                events.append((int(start),int(stop),side,previous,end))
    return events


def confirmed_pivots(xy, state, height, fps, mask_at, motion):
    events = []
    for start,stop,side,lo,hi in candidates(xy,state,height,fps):
        # The segmentation can include a reflection below a shiny shoe. Track
        # interior toe features in the RGB image relative to room features.
        delta = motion[max(0,start-1):stop,side,1]
        good = np.isfinite(delta).all(1)
        if good.sum() < max(2,.75*len(delta)):
            continue
        travel = np.cumsum(np.vstack((np.zeros(2),delta[good])),axis=0)
        if np.ptp(travel,axis=0).max() > .031*height:
            continue
        shoe = xy[lo:hi,17+3*side:20+3*side].reshape(-1,2)
        x,y = np.median(shoe,axis=0).astype(int)
        r = max(6,round(.14*height))
        patches = []
        for i in range(lo,hi):
            mask = mask_at(i)
            if mask is None:
                break
            crop = mask[max(0,y-r):y+r+1,max(0,x-r):x+r+1] > 0
            yy,xx = np.where(crop)
            if not len(yy) or yy.max() >= crop.shape[0]-1:
                break
            # Require the same pixels to lie near the bottom of the moving
            # shoe throughout the gap; overlap up at the shin is insufficient.
            lower = np.arange(crop.shape[0])[:,None] >= min(yy.max()-max(4,.05*height),r-max(2,.013*height))
            patches.append(crop & lower)
        if len(patches) != hi-lo:
            continue
        common = np.logical_and.reduce(patches)
        if common.sum() >= max(8,.00024*height**2):
            events.append((start,stop,side))
    return events
