"""Recognize a loaded knee and solve it on the fixed-ankle bend circle."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .arm_reach import from_shoulder
from .automatic_support import runs, smooth
from .contact import between
from .resting_body import project, unit


LEG_CHAINS = ((68, 69, 70), (73, 74, 75))


def surface_patch(vertices, knee, skin, skin_names, side, length):
    columns = [i for i, name in enumerate(skin_names) if name.startswith((side+'Leg', side+'Shin'))]
    allowed = np.flatnonzero(skin[:, columns].sum(axis=1) > .78)
    samples = np.unique(np.linspace(0, len(knee)-1, min(7, len(knee)), dtype=int))
    distance = np.linalg.norm(vertices[samples][:, allowed]-knee[samples, None], axis=-1)
    return allowed[np.median(distance, axis=0) < .135*length]


def intervals(leg, patch, xy, scores, normal, floor, focal, center, fps, braced=False):
    """Require a bent knee, a low skin surface, and a visible stationary image point."""
    hip, knee, ankle = np.moveaxis(leg, 1, 0)
    upper, lower = knee-hip, ankle-knee
    length = np.median(np.linalg.norm(upper, axis=1)+np.linalg.norm(lower, axis=1))
    if length < .1 or len(leg) < 5 or not len(patch[0]):
        return []
    bend = (unit(upper)*unit(lower)).sum(axis=1)
    shin_pitch = abs(unit(lower)@normal)
    height = (patch@normal-floor).min(axis=1)
    image_size = np.linalg.norm(project(hip, focal, center)-xy, axis=1)
    scale = max(20., np.quantile(image_size, .7))
    speed = np.linalg.norm(np.gradient(smooth(xy, fps, .13), axis=0), axis=1)*fps/scale
    residual = np.linalg.norm(project(knee, focal, center)-xy, axis=1)
    eligible = ((bend < .26) & (shin_pitch < .62) & (scores >= np.where(braced,3.2,3.45))
                & (height < .09*length) & (height > -.065*length)
                & (hip@normal-floor > .17*length)
                & (residual < .28*scale) & (speed < np.where(braced,.70,.57)))
    seed = (eligible & (scores >= np.where(braced,3.45,3.8)) & (speed < .32)
            & (height < np.where(braced,.080,.055)*length))
    return [(lo, hi) for lo, hi in runs(eligible)
            if hi-lo >= max(4, round(.15*fps)) and np.count_nonzero(seed[lo:hi]) >= max(2, round(.085*fps))]


def angle_path(leg, patch, pixels, normal, floor, focal, center, fps, start, stop):
    """Keep the hips and ankle endpoints fixed and choose a continuous knee arc."""
    hip, knee, ankle = np.moveaxis(leg, 1, 0)
    axes = unit(ankle-hip)
    angles = np.deg2rad(np.arange(-36., 37., 1.5))
    identity = int(np.argmin(abs(angles)))
    rotation = Rotation.from_rotvec((axes[:, None]*angles[None, :, None]).reshape(-1, 3))
    matrices = rotation.as_matrix().reshape(len(knee), len(angles), 3, 3)
    radial = patch-hip[:, None]
    points = np.einsum('taij,tpj->tapi', matrices, radial)+hip[:, None, None]
    level = points@normal-floor
    gaps = level.min(axis=2)
    # Measure the same skin area through the hold, so a new lowest vertex on
    # a curved kneecap cannot silently move the intended contact position.
    stance = level[start:stop, identity].mean(axis=0)
    pad = np.argsort(stance)[:max(4, len(stance)//12)]
    centers = points[:, :, pad].mean(axis=2)
    knee_options = np.einsum('taij,tj->tai', matrices, knee-hip)+hip[:, None]
    knee_image = project(knee_options, focal, center)
    reprojection = np.linalg.norm(knee_image-pixels[:, None], axis=2)
    predicted = np.argmin(abs(gaps[start:stop]-.003)+.028*angles[None]**2, axis=1)
    anchor = np.median(centers[np.arange(start,stop), predicted], axis=0)
    shift = centers-anchor
    horizontal = shift-(shift@normal)[..., None]*normal
    drift = np.linalg.norm(horizontal, axis=2)
    weights = np.zeros(len(knee)); weights[start:stop] = 1.
    fade = max(2., .15*fps)
    distance = np.maximum(start-np.arange(len(knee)), np.arange(len(knee))-stop+1)
    weights = np.maximum(weights, .65*np.clip(1.-distance/fade, 0., 1.)**2)
    contact_cost = ((gaps-.003)/.008)**2 + (drift/.022)**2
    screen_cost = np.maximum(reprojection-reprojection[:, identity,None]-1., 0.)/4.
    costs = (weights[:, None]*contact_cost + screen_cost**2 + (angles[None]/.29)**2
             + (np.maximum(-.002-gaps, 0.)/.006)**2)
    for sample in (0, len(knee)-1):
        if not start <= sample < stop:
            costs[sample, np.arange(len(angles)) != identity] = np.inf
    change = (angles[:, None]-angles[None, :])*fps/30.
    regularizer = (change/.15)**2
    regularizer[abs(change) > .25] += 110.
    total = costs[0]
    parents = []
    for row in costs[1:]:
        transitions = total[:, None]+regularizer
        parents.append(transitions.argmin(axis=0))
        total = transitions.min(axis=0)+row
    selected = [int(total.argmin())]
    for row in reversed(parents):
        selected.append(int(row[selected[-1]]))
    selected = selected[::-1]
    return axes, angles[selected], pad, anchor


def knee_at_ankle(leg, next_hip, swivel, hint):
    hip, knee, ankle = leg
    goal, reached = from_shoulder(hip, knee, ankle, next_hip, hint)
    axis = unit(ankle-next_hip)
    return next_hip+Rotation.from_rotvec(axis*swivel).apply(goal-next_hip), reached


def pelvis_path(legs, patch, thigh_weights, pixels, normal, floor, focal, center, start, stop, fps,
                other_knee=None):
    """Find a small shared pelvis correction when the knee arc alone cannot reach."""
    # The numerical Jacobian perturbs the shift by roughly 1e-8 m. With cached
    # float32 joints the unshifted pole and the first perturbation can round
    # differently, losing an entire frame of correction near the floor.
    legs, patch, thigh_weights, pixels, normal, center = (
        np.asarray(value, dtype=np.float64)
        for value in (legs, patch, thigh_weights, pixels, normal, center))
    if other_knee is not None:
        other_knee = tuple(np.asarray(v,dtype=np.float64) for v in other_knee)
    knee = legs[:, 0, 1]
    pad = np.argsort((patch[start:stop]@normal).mean(axis=0))[:max(4,len(thigh_weights)//12)]
    anchored = np.median(patch[start:stop][:,pad].mean(axis=1), axis=0)
    second = other_knee is not None
    target = np.zeros((len(legs),4+second))
    distance = np.linalg.norm(np.diff(legs,axis=2),axis=-1).sum(2)
    prev = np.zeros(target.shape[1])
    patches = [(patch,thigh_weights,pixels,pad,anchored)]
    if second:
        other_patch, other_share, other_pixels = other_knee
        other_pad = np.argsort((other_patch[start:stop]@normal).mean(0))[:max(4,len(other_share)//12)]
        other_anchor = np.median(other_patch[start:stop][:,other_pad].mean(1),axis=0)
        patches.append((other_patch,other_share,other_pixels,other_pad,other_anchor))
    for i in range(start,stop):
        def knee_residual(index,shift,turn,info):
            region, share, observed, indices, anchor = info
            hip,joint,ankle = legs[i,index]
            radial = region[i]-joint
            next_knee,reached = knee_at_ankle(legs[i,index],hip+shift,turn,normal)
            upper = between(joint-hip,next_knee-hip-shift)
            lower = between(ankle-joint,reached-next_knee)
            skin = next_knee+(radial@upper.T)*share[:,None]+(radial@lower.T)*(1.-share[:,None])
            gap = (skin@normal-floor).min()
            sideways = skin[indices].mean(0)-anchor
            sideways -= (sideways@normal)*normal
            screen = project(next_knee,focal,center)-observed[i]
            prior = project(joint,focal,center)-observed[i]
            return np.r_[(gap-.003)/(.0027 if second else .0038),sideways/.027,(screen-.65*prior)/5.]

        def residual(change):
            shift, turns = change[:3],change[3:]
            knees = [knee_residual(j,shift,turn,info) for j,(turn,info) in enumerate(zip(turns,patches))]
            reach = np.linalg.norm(legs[i,:,2]-legs[i,:,0]-shift,axis=1)-distance[i]
            return np.r_[np.concatenate(knees),np.maximum(reach+.0003,0.)/.001,
                         shift/.025,turns/.23,(change-prev)/([.014]*3+[.13]*len(turns))]

        limit = np.array([.044,.053,.044]+[.38]*len(patches))
        fit = least_squares(residual, prev, bounds=(-limit,limit), max_nfev=35,
                            ftol=1.e-5, xtol=1.e-5, gtol=1.e-5)
        target[i] = prev = fit.x
    transition = max(2, round(.16*fps))
    for distance_to_hold in range(1,transition+1):
        fraction = 1.-distance_to_hold/(transition+1)
        entry, exit = start-distance_to_hold, stop+distance_to_hold-1
        if entry>0:
            target[entry] = target[start]*fraction**2*(3.-2.*fraction)
        if exit<len(target)-1:
            target[exit] = target[stop-1]*fraction**2*(3.-2.*fraction)
    turns = target[:,3:] if second else target[:,3]
    return target[:,:3],turns,pad,anchored
