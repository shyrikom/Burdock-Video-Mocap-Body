"""Measure short, independent displacement along the shirt in the tracking cache."""
from collections import deque
import cv2
import numpy as np

from .landing_observations import length


def flow_pairs(preview, frames, positions, image_size, active, fps):
    """Use local crops, not a full video buffer. A missing preview has zero weight."""
    from research.track_torso_surface import track
    lag = max(1, round(fps*.071))
    count = len(frames)-lag
    motion = np.zeros((count,2))
    weight = np.zeros(count)
    # Stay away from the silhouette and sample both halves of the torso.
    coords = np.stack(np.meshgrid(np.linspace(.18,.82,7),np.linspace(.13,.87,9)),axis=-1).reshape(-1,2)
    recent = deque(maxlen=lag+1)
    for i, frame in enumerate(frames):
        image = None
        if active[i] and np.isfinite(positions[i]).all():
            path = preview/f'frame_{int(frame):04d}.jpg'
            if path.is_file():
                image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
            if image is not None and image.shape[::-1] != tuple(image_size):
                image = None
        recent.append(image)
        if i<lag or image is None or recent[0] is None:
            continue
        j = i-lag
        if frame-frames[j]!=lag or not active[j:i+1].all():
            continue
        a,b = positions[j],positions[i]
        delta,q = track(recent[0],image,a,b,coords)
        if q>.25 and np.isfinite(delta).all():
            motion[j] = delta.mean(0)
            weight[j] = q
    return motion,weight


def travel_observation(obs, lag, pairs):
    """A crossing arm or a moving background should not be a driver of the pelvis."""
    dxy,confidence = pairs
    measured = obs.torso.mean(1)
    move = measured[lag:]-measured[:-lag]
    scale = .5*(obs.scale[lag:]+obs.scale[:-lag])
    mismatch = length(dxy-move)*scale
    confidence = confidence*np.clip((.046-mismatch)/.032,0.,1.)
    return dxy,confidence,scale
