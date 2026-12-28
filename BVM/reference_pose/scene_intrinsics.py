"""Estimate focal length from orthogonal vanishing directions in the background."""
import cv2
import numpy as np

from .scene_gravity import estimate as scene_vertical


def background_segments(image, row):
    height, width = image.shape[:2]
    pixels = np.asarray(row['xy'][:23])
    score = np.asarray(row['scores'][:23])
    hull = np.zeros((height, width), dtype=np.uint8)
    if np.count_nonzero(score > 1.5) >= 4:
        cv2.fillConvexPoly(hull, cv2.convexHull(pixels[score > 1.5].astype(np.int32)), 255)
        radius = round(.05 * height) | 1
        hull = cv2.dilate(hull, np.ones((radius, radius), dtype=np.uint8))
    found = cv2.createLineSegmentDetector().detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))[0]
    if found is None:
        return np.empty((0, 2, 2))
    pairs = found.reshape(-1, 2, 2)
    vec = pairs[:, 1] - pairs[:, 0]
    length = np.linalg.norm(vec, axis=1)
    samples = pairs[:, :1] + np.linspace(0, 1, 9)[None, :, None] * vec[:, None]
    x, y = samples.astype(int).transpose(2, 0, 1)
    keep = (length > .09*height) & (abs(vec[:, 0]) > .25*length) & (abs(vec[:, 1]) > .10*length)
    keep &= (y < .94*height).all(1) & (hull[y.clip(0, height-1), x.clip(0, width-1)] == 0).all(1)
    return pairs[keep]


def fit_frame(segments, normal, focal, size):
    if len(segments) < 5:
        return None
    center = size / 2
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    weighted = np.sqrt(lengths)
    homogeneous = np.concatenate([segments, np.ones((*segments.shape[:2], 1))], axis=2)
    lines = np.cross(homogeneous[:, 0], homogeneous[:, 1]) / lengths[:, None]
    a, b = np.triu_indices(len(lines), 1)
    intersections = np.cross(lines[a], lines[b])
    same = abs(intersections[:, 2]) > .20
    intersections = intersections[same]
    if not len(intersections):
        return None
    points = intersections[:, :2] / intersections[:, 2, None]
    squared = -focal * ((points - center) @ normal[:2]) / normal[2]
    valid = (squared > (.63*focal)**2) & (squared < (1.45*focal)**2)
    valid &= abs(points[:, 0] - center[0]) < .65*size[0]
    points = points[valid]
    if not len(points):
        return None
    tolerance = max(2., .007 * min(size))
    d = np.abs(points @ lines[:, :2].T + lines[:, 2])
    support = weighted[None, :] * np.maximum(0, 1 - (d / (1.6*tolerance))**2)
    score = support.sum(1)
    sign = np.prod(lines[:, :2], axis=1) >= 0
    strong = d < tolerance
    score *= ((strong & sign).sum(1) >= 2) & ((strong & ~sign).sum(1) >= 2)
    best = int(score.argmax())
    if score[best] == 0:
        return None
    inliers = strong[best]
    if inliers.sum() < 7 or np.ptp(segments[inliers].mean(1)[:, 0]) < .22*size[0]:
        return None
    weights = weighted[inliers] ** .5
    selected = lines[inliers]
    point, *_ = np.linalg.lstsq(weights[:, None]*selected[:, :2], -weights*selected[:, 2], rcond=None)
    # The vertical vanishing point was measured with the initial intrinsics.
    # Orthogonality of the two world directions determines the new focal length.
    squared = -focal * ((point - center) @ normal[:2]) / normal[2]
    if squared <= 0:
        return None
    error = np.abs(selected[:, :2] @ point + selected[:, 2])
    return point, float(squared**.5), len(selected), float(np.median(error))


def estimate(folder, manifest, observations):
    """Return a focal candidate only when it survives across the shot."""
    if len(observations) < max(12, round(.70 * manifest['fps'])):
        return None, {'reason': 'Insufficient temporal room evidence'}
    normal, vertical = scene_vertical(folder, manifest, observations)
    if normal is None or abs(normal[2]) < .022:
        return None, {'reason': 'No well-conditioned background vertical'}
    focal = float(manifest['focal_px'])
    size = np.asarray(manifest['image_size'])
    indices = np.unique(np.linspace(0, len(observations)-1, 9).astype(int))
    fitted = []
    video = cv2.VideoCapture(manifest['source'])
    try:
        for i in indices:
            row = observations[i]
            video.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
            ok, image = video.read()
            if not ok:
                continue
            result = fit_frame(background_segments(image, row), normal, focal, size)
            if result:
                point, lens, count, error = result
                fitted.append(dict(frame=int(row['frame']), point=point.tolist(),
                                   focal_px=lens, lines=count, error_px=error))
    finally:
        video.release()
    report = {'observations': fitted, 'vertical': vertical}
    minimum = int(np.ceil(.72 * len(indices)))
    if len(fitted) < minimum:
        return None, dict(report, reason='No repeated horizontal vanishing point')
    points = np.asarray([row['point'] for row in fitted])
    lenses = np.asarray([row['focal_px'] for row in fitted])
    center = np.median(points, axis=0)
    consistent = np.linalg.norm(points - center, axis=1) < .018 * min(size)
    consistent &= abs(lenses - np.median(lenses)) < .055 * np.median(lenses)
    if consistent.sum() < minimum:
        return None, dict(report, reason='Unstable horizontal vanishing point')
    candidate = float(np.median(lenses[consistent]))
    if not .63*focal <= candidate <= 1.45*focal:
        return None, dict(report, reason='Focal candidate falls outside the supported range')
    return candidate, dict(report, candidate_focal_px=candidate,
                           consistent_frames=int(consistent.sum()))
