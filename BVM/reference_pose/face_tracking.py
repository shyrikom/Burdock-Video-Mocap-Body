"""Low-bandwidth pitch corrections from the already selected person's video track."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def matched_face(xyc, observations, *, profile=False):
    """Mask a wrong actor, occlusion, or a tracker frame far behind the face.

    Use the 7 common landmarks only. MediaPipe's visibility may remain close
    to one for a face seen from behind. It cannot establish visibility alone.
    """
    points = np.asarray(xyc, dtype=float).copy()
    if (points.shape != (len(observations), 7, 3)
            or not all(len(r.get('scores', ())) >= 7 and len(r.get('xy', ())) >= 7
                       for r in observations)):
        return None
    first = np.array([row['xy'][:7] for row in observations], dtype=float)
    scores = np.array([row['scores'][:7] for row in observations], dtype=float)
    if first.shape != points[:, :, :2].shape or scores.shape != points[:, :, 2].shape:
        return None
    if not np.isfinite(first).all() or not np.isfinite(scores).all():
        return None
    points[~np.isfinite(points).all(axis=(1, 2))] = 0.
    shoulders = np.linalg.norm(first[:, 5] - first[:, 6], axis=1)
    ears = np.linalg.norm(first[:, 3] - first[:, 4], axis=1)
    size = np.maximum(ears, .27*shoulders)
    if profile:
        # In profile both ears can project onto the same pixel and the
        # shoulders may overlap. Use the *visible* side's nose-to-ear span
        # only when two trackers agree on its length and direction.
        rows = np.arange(len(first))
        side = np.argmax(scores[:,3:5], axis=1) + 3
        dx = first[:,0,0] - first[rows,side,0]
        other = points[:,0,0] - points[rows,side,0]
        lateral = ((dx*other > 0) & (scores[rows,side] > 4.) &
                   (points[rows,side,2] > .65) & (np.abs(other-dx) < .4*np.abs(dx)+2.))
        size = np.maximum(size, np.where(lateral,np.minimum(np.abs(dx),np.abs(other)),0.))
    gap = np.linalg.norm(points[:, :, :2]-first, axis=2)
    valid = (size > 11.) & (gap[:, 0] < .52*size+4.) & (scores[:, 0] > 3.1)
    # Reject the entire sample when there is no reliable eye on the same face.
    valid &= np.any((scores[:, 1:3] > 3.1) & (gap[:, 1:3] < .50*size[:, None]+3.), axis=1)
    points[~valid] = 0.
    points[:, :, 2] *= np.clip((.6*size[:, None]+5.-gap)/5., 0., 1.)
    return points if np.any(valid) else None


def tracking_pitch(delta, confidence, observations, facing, fps):
    """Filter only the correction, never the neck motion or translation.

    Quickly varying corrections need dense, reliable observations. For a
    small or intermittently visible face only admit a sustained bias with
    consistent sign. A face turning away cannot extend the correction.
    """
    zero = np.zeros(len(delta))
    scores = np.array([r['scores'][:5] for r in observations], dtype=float)
    weights = confidence * np.clip((scores.min(axis=1)-3.)/2., 0., 1.)
    if np.count_nonzero(weights > .29) < max(5, round(.2*fps)):
        return zero
    if not np.isfinite(delta).all() or not np.isfinite(weights).all():
        return zero
    def smooth(x, seconds):
        return gaussian_filter1d(x, max(.5, seconds*fps), mode='reflect')
    density = smooth(weights, .42)
    bias = smooth(weights*delta, .42) / np.maximum(density, .02)
    votes = smooth(weights*np.sign(delta), .42)
    agreement = np.sign(bias)*votes / np.maximum(density, .02)
    keep = np.clip((agreement-.18)*2., 0., 1.) * np.clip(density/.16, 0., 1.)
    near = smooth(weights, .14)
    dense = np.clip((near-.31)/.37, 0., 1.)
    proposal = dense*smooth(delta, .05) + (1.-dense)*keep*bias
    # Ease out before the full profile and at prolonged gaps. A binary cut
    # here would manufacture a nod at either end of each occlusion.
    visible = smooth(np.clip((facing-.25)/.34, 0., 1.), .055)
    gate = np.clip(near/.10, 0., 1.)*visible
    proposal = smooth(np.clip(proposal, -.30, .30)*gate, .066)
    return proposal**3 / (proposal**2+.006**2)
