"""Associate paired image landmarks across brief occlusions and side errors."""

import numpy as np


def follow_pair(primary, independent, scale, fps, proximal, proximity):
    """Track both sides jointly so one observation cannot stand for two limbs.

    Inputs are two (frame, side, x/y/confidence) tracks. The labels proposed
    by a detector are a prior. Motion through neighbouring frames and spatial
    agreement between detectors can outweigh that prior.
    """
    points = np.stack((primary, primary[:, ::-1], independent, independent[:, ::-1]), axis=1)
    confidence = np.clip(np.nan_to_num(points[..., 2]), 0., 1.)
    points = np.nan_to_num(points[..., :2])
    count = len(points)
    speed = max(4., .15*scale*30./fps)
    acceleration = max(3., .085*scale*(30./fps)**2)
    d = np.linalg.norm(points[:, :, :, None] - points[:, [2, 3, 0, 1], None], axis=-1)
    agreement = d.min(3)
    cost = ((1-confidence)*2.8 + .38*np.minimum(agreement/acceleration, 3.)).mean(2)
    cost += np.array([.12, .44, 0., .44])
    near = np.linalg.norm(points-proximal[:,None],axis=-1)/scale
    cost += proximity*np.minimum(near,1.6).mean(2)
    cost += .9 * (np.linalg.norm(points[:,:,0]-points[:,:,1],axis=-1)<.045*scale)
    velocity = (points[1:,None]-points[:-1,:,None])/speed
    steps = .18*np.minimum((velocity**2).sum(-1), 30.).mean(-1)
    scores = cost[0,:,None] + cost[1,None] + steps[0]
    previous = []
    for i in range(2, count):
        acceleration_error = (points[i,None,None] - 2*points[i-1,None,:,None]
                              + points[i-2,:,None,None])/acceleration
        curvature = .45*np.minimum((acceleration_error**2).sum(-1), 60.).mean(-1)
        choices = scores[:,:,None]+curvature
        previous.append(choices.argmin(axis=0))
        scores = choices.min(axis=0)+cost[i,None]+steps[i-1]
    a,b = np.unravel_index(scores.argmin(), scores.shape)
    route = [b,a]
    for back in reversed(previous):
        a,b = back[a,b],a
        route.append(a)
    route = np.asarray(route[::-1])
    track = points[np.arange(count),route]
    quality = confidence[np.arange(count),route]
    corroborated = agreement[np.arange(count),route] < max(4., .17*scale)
    return track, quality, corroborated
