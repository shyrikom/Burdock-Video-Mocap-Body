"""Fit a hidden resting knee to the observed outline with fixed leg endpoints."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .contact import between
from .grip import set_world, world_fk
from .resting_body import project, unit


def read_frames(source, indices):
    capture = cv2.VideoCapture(source)
    images = []
    try:
        previous = -2
        for frame in indices:
            if frame != previous + 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            ok, image = capture.read()
            if not ok:
                return []
            images.append(image)
            previous = frame
    finally:
        capture.release()
    return images


def actor_rect(track, margin=.62):
    center = track[:, 1:3]
    radius = track[:, 3:] * margin
    return np.c_[center - radius, center + radius]


def static_view(first, images, excluded):
    """Require background features to stay fixed across the candidate window."""
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    allowed = np.full(gray.shape, 255, dtype=np.uint8)
    allowed[round(gray.shape[0]*.92):] = 0
    for x0, y0, x1, y1 in excluded.astype(int):
        cv2.rectangle(allowed, (x0, y0), (x1, y1), 0, -1)
    features = cv2.goodFeaturesToTrack(gray, 180, .015, 10, mask=allowed)
    if features is None or len(features) < 24:
        return False
    for image in images:
        second = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, valid, error = cv2.calcOpticalFlowPyrLK(gray, second, features, None)
        if found is None or valid is None:
            return False
        good = (valid[:, 0] > 0) & (error[:, 0] < 16)
        if good.sum() < 20:
            return False
        shift = np.linalg.norm(found[good, 0] - features[good, 0], axis=1)
        if np.median(shift) > 1.25 or np.quantile(shift, .85) > 2.75:
            return False
    return True


def outline_distances(manifest, frame_indices, leg_pixels, observed):
    track = np.asarray(manifest['bbox_keyframes'], dtype=float)
    if frame_indices[-1] >= len(track):
        return None
    height, width = manifest['image_size'][::-1]
    roi_lo = np.maximum(np.floor(leg_pixels.min(axis=(0, 1)) - 22).astype(int), 0)
    roi_hi = np.minimum(np.ceil(leg_pixels.max(axis=(0, 1)) + 22).astype(int), (width, height))
    if np.min(roi_hi - roi_lo) < 20:
        return None
    rectangles = actor_rect(track)
    separated = ((rectangles[:, 2:] < roi_lo) | (rectangles[:, :2] > roi_hi)).any(axis=1)
    before = np.flatnonzero(separated[:frame_indices[0]])
    if len(before) < 5:
        return None
    background_indices = before[np.linspace(0, len(before)-1, 5).astype(int)]
    selected = np.r_[background_indices, frame_indices]
    images = read_frames(manifest['source'], track[selected, 0].astype(int))
    if not images:
        return None
    snapshots, samples = images[:5], images[5:]
    if not static_view(snapshots[0], [*snapshots[1:], *samples[::3], samples[-1]], rectangles[selected]):
        return None
    x0, y0 = roi_lo
    x1, y1 = roi_hi
    background = np.stack([img[y0:y1, x0:x1] for img in snapshots])
    plate = np.median(background, axis=0).astype(np.uint8)
    variation = np.abs(background.astype(np.float32) - plate).max(axis=3)
    if np.quantile(variation, .93) > 10:
        return None

    distances = []
    for image, points in zip(samples, observed):
        difference = cv2.absdiff(image[y0:y1, x0:x1], plate).max(axis=2)
        fg = cv2.morphologyEx((difference > 22).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), dtype=np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        # Use components around the observed leg ends to ignore unrelated motion.
        seeds = np.zeros_like(fg)
        for x, y in (points - roi_lo).round().astype(int):
            cv2.circle(seeds, (int(x), int(y)), 9, 1, -1)
        near = np.bincount(labels[seeds != 0], minlength=count)
        components = (near >= 12) & (stats[:, cv2.CC_STAT_AREA] >= 35)
        components[0] = False
        actor = components[labels]
        if actor.sum() < 65 or actor.mean() > .8:
            return None
        distances.append(cv2.distanceTransform((~actor).astype(np.uint8), cv2.DIST_L2, 5))
    return np.stack(distances), roi_lo


def trace_knee(hip, knee, ankle, distances, origin, manifest, normal, floor):
    axes = unit(ankle - hip)
    radial = knee - hip
    pivot = hip + (radial * axes).sum(1, keepdims=True)*axes
    radial = knee - pivot
    radians = np.deg2rad(np.arange(-84, 85, 2))
    circle = (np.cos(radians)[None, :, None]*radial[:, None]
              + np.sin(radians)[None, :, None]*np.cross(axes, radial)[:, None])
    candidates = pivot[:, None] + circle
    center = np.asarray(manifest['image_size']) / 2
    pixels = (project(candidates, manifest['focal_px'], center) - origin).round().astype(int)
    x, y = pixels.transpose(2, 0, 1)
    amount = distances[np.arange(len(knee))[:, None],
                       y.clip(0, distances.shape[1]-1), x.clip(0, distances.shape[2]-1)]
    outside = ((x < 0) | (x >= distances.shape[2]) | (y < 0) | (y >= distances.shape[1]))
    amount[outside] += 30
    identity = len(radians)//2
    before = amount[:, identity]
    if np.count_nonzero(before > 5.) < 3:
        return None

    costs = .09*np.maximum(amount-2, 0)**2 + 1.25*radians[None, :]**2
    height = candidates @ normal - floor
    costs += 3000*np.maximum(.075-height, 0)**2
    frame_rate = manifest['fps']/30.
    total = np.full(len(radians), np.inf)
    total[identity] = costs[0, identity]
    pointers = []
    for i in range(1, len(knee)):
        transport = between(axes[i-1], axes[i])
        previous = unit(circle[i-1] @ transport.T)
        current = unit(circle[i])
        delta = np.arccos(np.clip(previous @ current.T, -1., 1.))
        # Compare the actual knee-plane motion, including jitter in the seed.
        # Avoid jumps while retaining the source timing of the resting pose.
        transitions = 1.2*(delta*frame_rate/.15)**2
        transitions[delta*frame_rate > .39] += 140
        paths = total[:, None] + transitions
        pointers.append(paths.argmin(0))
        total = paths.min(0) + costs[i]
    selected = [int(total.argmin())]
    for previous in reversed(pointers):
        selected.append(previous[selected[-1]])
    selected = np.array(selected[::-1])
    after = amount[np.arange(len(knee)), selected]
    if (np.maximum(after-2, 0).sum() > .65*np.maximum(before-2, 0).sum()
            or np.max(after-before) > 2.5):
        return None
    return axes, radians[selected], before, after


def repair(manifest, observations, evidence, params, mesh, skeleton, support, native, engine):
    frames = params['source_frames']
    state = support['state']
    first = max(evidence['review_frames'][1],
                evidence['review_frames'][-2] - max(1, round(.05*manifest['fps'])))
    use = np.flatnonzero(frames >= first)
    if len(use) < 7 or (state[use] > 0).any():
        return {'status': 'outside_free_rest'}
    side = int(evidence['near_hand'] == 'left')
    hip, knee, ankle = ((68,69,70), (73,74,75))[side]
    body_ids = ((11,13,15), (12,14,16))[side]
    confidence = np.array([observations[i]['scores'][body_ids[1]] for i in use])
    if np.median(confidence) >= 3.4:
        return {'status': 'visible_knee'}
    baseline = skeleton['transforms']
    leg = baseline[use, :, :3, 3][:, [hip,knee,ankle]]
    leg_pixels = project(leg, manifest['focal_px'], np.asarray(manifest['image_size'])/2)
    observed = np.asarray([observations[i]['xy'] for i in use])[:, body_ids]
    lookup = {int(row[0]): i for i, row in enumerate(manifest.get('bbox_keyframes', []))}
    if not all(int(frame) in lookup for frame in frames[use]):
        return {'status': 'missing_video_frames'}
    local = np.array([lookup[int(frame)] for frame in frames[use]])
    outline = outline_distances(manifest, local, leg_pixels, observed[:, [0,2]])
    if outline is None:
        return {'status': 'unconfirmed_outline'}
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    traced = trace_knee(*leg.transpose(1,0,2), *outline, manifest, normal, floor)
    if traced is None:
        return {'status': 'outline_consistent'}
    axes, angles, before, after = traced
    changed = abs(angles) > 1.e-7
    edited = use[changed]
    updated = params['poses'][edited].copy()
    for pose, frame, axis, angle in zip(updated, edited, axes[changed], angles[changed]):
        translation = params['translation'][frame]
        original = world_fk(pose, translation, native)
        turn = Rotation.from_rotvec(axis*angle).as_matrix()
        set_world(pose, original, hip, turn @ original[hip,:3,:3], native)
        set_world(pose, world_fk(pose, translation, native), ankle, original[ankle,:3,:3], native)

    from .native_surface import decoder, surface

    runtime = decoder(engine, params, native)
    vertices, joints, world = surface(runtime, updated, params['translation'][edited])
    ground_before = mesh['vertices_camera'][edited] @ normal - floor
    ground_after = vertices @ normal - floor
    penetration = np.minimum(ground_before.min(1), 0) - np.minimum(ground_after.min(1), 0)
    protected = np.setdiff1d(np.arange(world.shape[1]), [hip,knee])
    matrix_error = np.max(abs(world[:,protected] - baseline[edited][:,protected]))
    hip_error = np.max(abs(world[:,hip,:3,3] - baseline[edited,hip,:3,3]))
    sole_change = 0.
    heel_change = 0.
    for name in ('sole_left', 'sole_right'):
        ids = support[name]
        old_height = ground_before[:, ids]
        new_height = ground_after[:, ids]
        # Preserve the lowest surface on each foot. Skin at the ankle seam
        # may deform as the calf turns even with a fixed foot transform.
        low = (old_height <= old_height.min(1, keepdims=True) + .012)
        movement = np.linalg.norm(vertices[:,ids] - mesh['vertices_camera'][edited][:,ids], axis=2)
        heel_change = max(heel_change, np.max(abs(new_height.min(1) - old_height.min(1))))
        sole_change = max(sole_change, movement[low].max())
    protected_surface = dict(max_added_penetration_mm=float(penetration.max()*1000),
                             max_sole_change_mm=float(sole_change*1000),
                             max_heel_height_change_mm=float(heel_change*1000),
                             max_unchanged_matrix_error=float(matrix_error))
    if penetration.max() > .003 or max(matrix_error, hip_error) > 1.e-4 or heel_change > .002 or sole_change > .005:
        return dict(protected_surface, status='protected_surface_rejected')
    params['poses'][edited] = updated
    mesh['vertices_camera'][edited] = vertices
    mesh['joints_camera'][edited] = joints
    skeleton['transforms'][edited] = world
    return dict(protected_surface, status='applied', side=['left','right'][side], source_frames=frames[edited].tolist(),
                max_outline_distance_before_px=float(before.max()), max_outline_distance_after_px=float(after.max()))
