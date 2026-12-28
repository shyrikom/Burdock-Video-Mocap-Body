"""Distinguish a sustained raised heel from a flat shoe when a knee drops low."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .motion_path import log_rotation, exp_rotation
from .contact import between

from .automatic_support import runs


def raised_heel_stances(x, xy, scores, support, focal, fps):
    """Use the visible heel, both toe traces and the folded shin in combination.

    Return only corrections of an existing plant. This routine cannot add
    contact frames, or convert a takeoff, a crawl or a sliding foot into one.
    """
    state = support['state']
    found = np.zeros_like(state,dtype=bool)
    up = support['ground_normal']
    if (not 12<=fps<=125 or focal<=0 or up[1]>-.82 or len(xy)!=len(state)
            or xy.shape[1]<23 or scores.shape[1]<23):
        return found
    down = -up[:2]/np.linalg.norm(up[:2])
    floor = support['ground_offset']
    leg = float(support['leg_length_m'])
    for side,ankle in enumerate((70,75)):
        marks = [15+side,17+3*side,18+3*side,19+3*side]
        for a,b in runs(state[:,side]>0):
            st = state[a:b,side]
            if (b-a<max(5,round(.22*fps)) or not (st==3).any()
                    or not (st==1).any() or (st==2).any() or support['low_torso'][a:b].any()
                    or np.mean(state[a:b,1-side]>0)<.60):
                continue
            sample = x[a:b]
            knee = sample[:,ankle-1]
            height = knee@up-floor
            # The trailing shin approaches horizontal under compression, with
            # the ankle above its knee. A mere rise onto the toes cannot pass.
            low = (height<.14*leg) & ((sample[:,ankle]-knee)@up>.05*leg)
            if low.sum()<max(2,round(.07*fps)):
                continue
            observations = xy[a:b,marks]
            scale = sample[:,ankle,2]/focal
            reliable = (np.isfinite(observations).all((1,2))
                        & (scores[a:b,marks].min(1)>2.55) & (scale>0))
            if reliable.mean()<.76 or np.sum(reliable & low)<2:
                continue
            toe = observations[:,1:3].mean(1)
            still = np.linalg.norm(toe-np.median(toe[reliable],axis=0),axis=1)*scale
            heel_lift = ((toe-observations[:,3])@down)*scale
            ankle_lift = ((toe-observations[:,0])@down)*scale
            steep = ((heel_lift>.15*leg) & (ankle_lift>.112*leg)
                     & (((sample[:,ankle]-sample[:,ankle+1])@up)>.067*leg))
            if ((steep & reliable).mean()>=.73 and steep[reliable & (st==3)].sum()>.72*(st==3).sum()
                    and np.quantile(still[reliable],.9)<.05*leg):
                found[a:b,side] = True
    return found


def forefoot_ray(xy, scores, side, anchor, up, plane, center, focal, leg):
    """Use the middle of the shoe tip and the known height of the toe joint."""
    ids = [17+3*side,18+3*side]
    seen = (scores[:,ids].min(1)>2.55) & np.isfinite(xy[:,ids]).all((1,2))
    if np.count_nonzero(seen)<3:
        return anchor
    pixel = np.median(xy[seen][:,ids].mean(1),axis=0)
    lift = .03*leg*focal/max(anchor[2],.25)
    ray = np.r_[(pixel+lift*up[:2]-center)/focal,1.]
    if abs(ray@up)<.12:
        return anchor
    point = ray*(plane/(ray@up))
    if (point[2]<=.25 or np.linalg.norm(anchor-point)>.39*leg):
        return anchor
    return point


def follow_ankle(rotation, offset, pivot, image, confidence, center, focal, fps):
    """Adjust the hindfoot about a fixed ball joint, retaining unobserved twist."""
    vectors = rotation@offset
    ankle = pivot-vectors
    targets = ankle.copy()
    seen = np.isfinite(image).all(1)&(confidence>2.5)
    if seen.mean()<.75 or (ankle[:,2]<.3).any():
        return rotation
    targets[seen,:2] = (image[seen]-center)/focal*ankle[seen,2:]
    desired = pivot-targets
    if np.any(np.linalg.norm(desired,axis=1)<.05):
        return rotation
    change = log_rotation(np.stack([between(v,g) for v,g in zip(vectors,desired)]))
    change = gaussian_filter1d(change,max(.75,.046*fps),axis=0,mode='nearest')
    turn = np.minimum(.83,.4/np.maximum(1.e-5,np.linalg.norm(change,axis=1)))
    return exp_rotation(change*turn[:,None])@rotation
