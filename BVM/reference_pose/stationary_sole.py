"""Find missed flat support from room-relative motion and a known floor footprint."""
import numpy as np
from scipy.ndimage import binary_closing


def missed_intervals(xy, state, flow, room, fps):
    inverse = np.linalg.inv(room)
    fixed = np.einsum("nij,nkj->nki", inverse[:, :2, :2], xy) + inverse[:, None, :2, 2]
    height = np.nanmedian(fixed[:, 15:17, 1].max(axis=1) - fixed[:, 0, 1])
    if not np.isfinite(height) or height < 40 or len(xy) < 7:
        return []
    window = max(3, int(round(.16*fps)) | 1)
    events = []
    for side, (toe, heel) in enumerate(((17,19), (20,22))):
        foot = fixed[:, [toe, heel]]
        speed = np.linalg.norm(foot[2:] - foot[:-2], axis=-1).max(1)*(.5*fps/height)
        quiet = np.r_[False, speed < .29, False]
        if flow is not None:
            moving = np.linalg.norm(flow[:, side], axis=-1) * fps / height
            stationary = np.r_[(moving < .175).all(1), False]
            votes = np.convolve(stationary.astype(int), np.ones(min(window,len(xy))), "same")
            quiet &= votes >= np.ceil(.4 * window)
        supported = binary_closing(quiet, np.ones(3))
        missing = supported & (state[:,side] == 0)
        flat = np.flatnonzero(state[:,side] == 3)
        for start,end in np.flatnonzero(np.diff(np.r_[False,missing,False])).reshape(-1,2):
            if end-start < max(5,round(.2*fps)) or len(flat)==0:
                continue
            patch = foot[start:end]
            if np.ptp(patch, axis=0).max() > .032*height:
                continue
            median = np.median(patch,axis=0)
            distances = np.linalg.norm(foot[flat] - median,axis=-1).max(1)
            nearest = int(flat[distances.argmin()])
            # Texture can be still on a foot held in the air. Require a
            # previously grounded footprint nearby and an arriving leg.
            earlier = foot[max(0,start-round(.30*fps)):start]
            if not len(earlier) or distances.min()>.083*height:
                continue
            if np.max(np.linalg.norm(earlier-median,axis=-1)) < .055*height:
                continue
            events.append((int(start),int(end),side,nearest))
    return events
