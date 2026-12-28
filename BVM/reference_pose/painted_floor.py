"""Estimate floor orientation from repeated painted court or lane markings."""
import cv2
import numpy as np


def segments(image, pose):
    height, width = image.shape[:2]
    y = pose[:, 1]
    torso = np.linalg.norm(pose[[11, 12], :2].mean(0)-pose[[5, 6], :2].mean(0))
    y_min = y[[11, 12]].mean() - .60*torso
    hull = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pose[:23].astype(np.int32)), 255)
    hull = cv2.dilate(hull, np.ones((23, 23), dtype=np.uint8))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    found = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(gray, (3, 3), .65))[0]
    if found is None:
        return np.empty((0, 2, 2))
    pairs = found.reshape(-1, 2, 2)
    vec = pairs[:, 1] - pairs[:, 0]
    lengths = np.linalg.norm(vec, axis=1)
    valid = (lengths > .075*width) & (np.abs(vec[:, 0]) > .7*lengths)
    pairs, vec, lengths = pairs[valid], vec[valid], lengths[valid]
    n = np.c_[-vec[:, 1], vec[:, 0]]/lengths[:, None]
    points = pairs[:, :1] + np.linspace(.1, .9, 13)[None, :, None]*vec[:, None]
    pad = max(4, round(width*.006))
    near = np.arange(-pad, pad+1)
    offsets = np.r_[near, -2*pad, 2*pad]
    sampled = np.rint(points[:, :, None] + offsets[None, None, :, None]*n[:, None, None]).astype(int)
    xx, yy = sampled.clip([0, 0], [width-1, height-1]).transpose(3, 0, 1, 2)
    brightness = gray[yy, xx].astype(float)
    k = brightness[:, :, :-2].argmax(2)[:, :, None]
    stripe = np.take_along_axis(brightness, k, axis=2)[..., 0]
    chroma = np.take_along_axis(hsv[yy, xx, 1], k, axis=2)[..., 0]
    ridge = (stripe - brightness[:, :, -2:].max(2) > 14) & (stripe > 145) & (chroma < 110)
    ridge &= (points[:, :, 1] > y_min) & (hull[yy[...,pad], xx[...,pad]] == 0)
    keep = ridge.sum(1) >= 9
    return pairs[keep]


def stripe_groups(pairs, size):
    """Fuse repeated pieces and both edges of an individual stripe."""
    width, height = size
    if len(pairs) < 2:
        return []
    slopes = np.diff(pairs[:, :, 1], axis=1)[:, 0]/np.diff(pairs[:, :, 0], axis=1)[:, 0]
    center = pairs.mean(axis=1)
    intercept = center[:, 1] - (center[:, 0] - width/2)*slopes
    lengths = abs(np.diff(pairs[:, :, 0], axis=1)[:, 0])
    order = np.argsort(-lengths)
    used = np.zeros(len(pairs), dtype=bool)
    result = []
    for i in order:
        if used[i]:
            continue
        group = ~used & (abs(slopes-slopes[i]) < .045) & (abs(intercept-intercept[i]) < .024*height)
        used[group] = True
        support = np.ptp(pairs[group, :, 0])
        slope, y_mid = np.average(np.column_stack((slopes[group], intercept[group])),
                                  axis=0, weights=lengths[group]**2)
        result.append((slope, y_mid, support))
    return result


def estimate_frame(pairs, size, focal):
    width, height = size
    groups = stripe_groups(pairs, size)
    crosswise = sorted((g for g in groups if abs(g[0]) < .11 and g[2] > .31*width),
                       key=lambda g: -g[1])
    lengthwise = sorted((g for g in groups if .18 < abs(g[0]) < .85 and g[2] > .122*width),
                        key=lambda g: -g[2])
    if len(crosswise) < 2:
        return None
    near, far = crosswise[:2]
    if near[1]-far[1] < .14*height or abs(near[0]-far[0]) > .13:
        return None

    def intersection(first, second):
        m0, b0, _ = first
        m1, b1, _ = second
        return np.cross([-m0, 1., height/2-b0], [-m1, 1., height/2-b1])

    across = intersection(near, far)
    for i, first in enumerate(lengthwise):
        for second in lengthwise[i+1:]:
            if first[0]*second[0] <= 0 or abs(first[0]-second[0]) < .052:
                continue
            depth = intersection(first, second)
            point = depth[:2]/depth[2]+size/2
            if not (-.48*width < point[0] < 1.48*width and -.3*height < point[1] < .53*height):
                continue
            horizon = np.cross(depth, across)
            normal = horizon*[focal, focal, 1.]
            normal /= np.linalg.norm(normal)
            if normal[1] > 0:
                normal = -normal
            if abs(normal[0]) > .07 or normal[2] > -.027 or normal[2] < -.4:
                continue
            return normal
    return None


def estimate(manifest, observations):
    """Require a common horizon across the shot and independent line families."""
    size = np.asarray(manifest['image_size'])
    focal = float(manifest['focal_px'])
    report = {'method': 'painted_floor_markings', 'accepted': False}
    if len(observations) < 12:
        return None, report
    samples = np.linspace(0, len(observations)-1, 12, dtype=int)
    video = cv2.VideoCapture(manifest['source'])
    trials = []
    try:
        for index in samples:
            row = observations[index]
            pose = np.asarray(row['xy'])
            confidence = np.asarray(row['scores'])
            if (confidence[[5, 6, 11, 12]] <= 1.5).any() or not np.isfinite(pose[:23]).all():
                continue
            video.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
            ok, image = video.read()
            if not ok or tuple(image.shape[1::-1]) != tuple(size):
                continue
            normal = estimate_frame(segments(image, pose), size, focal)
            if normal is not None:
                trials.append((row['frame'], normal))
    finally:
        video.release()
    if len(trials) < 7:
        return None, dict(report, fitted_frames=len(trials))

    normals = np.stack([item[1] for item in trials])
    mode = np.median(normals, axis=0)
    mode /= np.linalg.norm(mode)
    deviation = np.degrees(np.arccos(np.clip(normals@mode, -1., 1.)))
    keep = deviation < 1.75
    good = [trial[0] for trial, supported in zip(trials, keep) if supported]
    duration = observations[-1]['frame'] - observations[0]['frame']
    if len(good) < 7 or good[-1]-good[0] < .68*duration:
        return None, dict(report, fitted_frames=len(trials), consistent_frames=good)
    normal = normals[keep].mean(axis=0)
    normal /= np.linalg.norm(normal)
    roll = np.degrees(np.arctan2(-normal[0], -normal[1]))
    horizon_y = size[1]/2 - focal*normal[2]/normal[1]
    return normal, dict(report, accepted=True, normal=normal.tolist(), consistent_frames=good,
                        roll_deg=float(roll), horizon_center_y_px=float(horizon_y),
                        maximum_frame_deviation_deg=float(deviation[keep].max()))
