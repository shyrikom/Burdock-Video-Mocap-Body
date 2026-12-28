"""Use landmarks from the selected person's first pass for portable captures.

The path solver takes two detectors on the original video grid. Only the
common joints are mapped. No finger, outside toe or invisible point is inferred.
"""
from pathlib import Path
import json
import numpy as np

# Indices in the secondary observation layout and MediaPipe Pose respectively.
# The toe is a single forefoot landmark. It does not also stand for a little toe.
COMMON = {
    0:0, 1:2, 2:5, 3:7, 4:8, 5:11, 6:12, 7:13, 8:14, 62:15, 41:16,
    9:23, 10:24, 11:25, 12:26, 13:27, 14:28, 15:31, 17:29, 18:32, 20:30,
}


def match_body(raw, frames, observations):
    """Return visible landmarks for one person only, or None without enough support."""
    count=len(frames)
    if (count<8 or len(observations)!=count or np.shape(raw)!=(count,33,3)
            or np.shape(frames)!=(count,) or not np.all(np.diff(frames)==1)):
        return None
    try:
        if not np.array_equal(frames, [v['frame'] for v in observations]):
            return None
        torso=[5,6,11,12]
        xy=np.array([v['xy'][:13] for v in observations],dtype=float)
        scores=np.array([v['scores'][:13] for v in observations],dtype=float)
        if xy.shape!=(count,13,2) or scores.shape!=(count,13):
            return None
        primary=xy[:,torso]
        scores=scores[:,torso]
    except (KeyError,TypeError,ValueError,IndexError):
        return None
    if not np.isfinite(primary).all() or not np.isfinite(scores).all():
        return None
    alt=np.zeros((count,63,3),dtype=np.float32)
    alt[:,list(COMMON)]=raw[:,list(COMMON.values())]
    alt[~np.isfinite(alt).all(axis=(1,2))]=0.
    alt[...,2]=np.clip(alt[...,2],0.,1.)
    # Require support at both ends of the same torso. In profile an anatomical
    # side can swap, so compare the midpoints and at least one point per pair.
    other=alt[:,[5,6,9,10]]
    mid=primary.reshape(-1,2,2,2).mean(axis=2)
    length=np.linalg.norm(mid[:,0]-mid[:,1],axis=1)
    gap=np.linalg.norm(mid-other[:,:,:2].reshape(-1,2,2,2).mean(axis=2),axis=2)
    agree=(np.linalg.norm(primary-other[:,:,:2],axis=2)<(.30*length[:,None]+4.))
    agree &= (other[:,:,2]>.48) & (scores>1.9)
    visible=agree.reshape(-1,2,2).any(2).all(1)
    valid=(length>15.) & visible & (gap<.23*length[:,None]+4.).all(1)
    if valid.sum() < max(6, .42*count):
        return None
    alt[~valid]=0.
    # MediaPipe reports visibility and presence, not detector heatmap scores.
    # Limit the influence of small, hard-to-see hands and toes. The second
    # solver still checks reprojection, contact drift and collisions on the mesh.
    alt[:,[41,62,15,17,18,20],2]*=.88
    alt[:,:,2]=np.clip((alt[:,:,2]-.12)/.88,0.,.93)
    return alt


def write_evidence(folder):
    folder=Path(folder)
    source=folder/'body_tracking.npz'
    if not source.is_file():
        return None
    with np.load(source,allow_pickle=False) as track:
        frames=track['source_frames']
        obs=json.loads((folder/'observations.json').read_text(encoding='utf-8'))
        matched=match_body(track['xyc'],frames,obs)
    if matched is None:
        return None
    with np.load(folder/'final_parameters.npz',allow_pickle=False) as params:
        if not np.array_equal(frames,params['source_frames']):
            return None
    path=folder/'tracked_motion.npz'
    np.savez(path,source_frames=frames,xyc=matched,provider='mediapipe_pose')
    return path
