"""Fit visible head, shoulder and palm evidence to a grounded native capture."""

import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .automatic_support import runs
from .body_support import torso_support_intervals
from .grip import set_world, world_fk


class NoSupportedRoll(Exception):
    """Current geometry does not corroborate the observed roll."""


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def points_by_bone(vertices, heights, weights, skin_names, names, world, pinned=()):
    # Sample the bottom of each anatomical region across the clip. Bind each
    # posed sample in the main bone frame for the contact optimization, then
    # measure the result on the exact native surface after skinning.
    dominant = weights.argmax(axis=1)
    columns = np.array([names.index(name.split('Twist')[0]) if name.split('Twist')[0] in names else 0
                        for name in skin_names])
    attached = columns[dominant]
    samples, bones = [], []
    for bone in np.unique(attached):
        ids = np.flatnonzero(attached == bone)
        if len(ids) < 6:
            continue
        near = np.argsort(heights[:, ids], axis=1)[:, :6]
        if names[bone] in pinned:
            # The lowest part of the skull or palm can change when it turns.
            # Include supporting vertices in all directions in its local frame.
            rest = (vertices[0, ids] - world[0, bone, :3, 3]) @ world[0, bone, :3, :3]
            directions = np.indices((5, 5, 5)).reshape(3, -1).T - 2
            outline = np.unique((rest @ directions.T).argmax(0))
            near = np.column_stack([near, np.broadcast_to(outline, (len(near), len(outline)))])
        samples.append(ids[near])
        bones.extend([bone]*near.shape[1])
    bones = np.array(bones)
    local = vertices[np.arange(len(vertices))[:, None], np.concatenate(samples, axis=1)]
    transforms = world[:, bones]
    local = np.einsum('nbi,nbij->nbj', local - transforms[..., :3, 3], transforms[..., :3, :3])
    return local, bones


def rotation(delta):
    a, b, c = delta.unbind(-1)
    zero = torch.zeros_like(a)
    skew = torch.stack((zero, -c, b, c, zero, -a, -b, a, zero), -1).reshape(*a.shape, 3, 3)
    angle = delta.norm(dim=-1)[..., None, None]
    return (torch.eye(3, dtype=delta.dtype) + torch.sinc(angle / torch.pi) * skew
            + .5 * torch.sinc(angle / (2*torch.pi)).square() * (skew @ skew))


def solve(body, face_path=None, contacts=(), pose=None):
    manifest = load(body/'manifest.json')
    names = load(body/'joint_names.json')
    native = dict(np.load(body/'native_cache.npz', allow_pickle=False))
    params = dict(np.load(body/'final_parameters.npz', allow_pickle=False))
    support = dict(np.load(body/'support.npz', allow_pickle=False))
    vertices = np.load(body/'solved/geometry.npz')['vertices_camera']
    world = np.load(body/'solved/transforms.npz')['transforms']
    normal, plane = support['ground_normal'], float(support['ground_offset'])
    height = vertices @ normal - plane
    weights = np.load(body/'skinning.npz')['weights']
    skin_names = load(body/'skin_joint_names.json')
    regions = [i for i, name in enumerate(skin_names)
               if name in ('Hips', 'Spine1', 'Spine2', 'Chest', 'LeftShoulder', 'RightShoulder')]
    core = weights[:, regions].sum(1) > .72
    core_height = np.min(height[:, core], axis=1)
    annotated = list(contacts)
    visible_pose = pose or {}
    pinned_names = {'Head'} | {
        entry['joint'] for entry in annotated + visible_pose.get('above_floor', [])
    }
    local, bones = points_by_bone(vertices, height, weights, skin_names, names, world,
                                  pinned_names)
    near_core = np.isin(bones, [names.index(skin_names[i]) for i in regions])
    positions = world[..., :3, 3]
    spine = positions[:, [13, 41]].mean(1) - positions[:, [68, 73]].mean(1)
    tilt = abs(spine @ normal) / np.linalg.norm(spine, axis=-1)
    free = np.all(support['state'] == 0, axis=1)
    eligible = (tilt < .55) & (core_height < .19)
    contact, clearance = np.zeros(len(world)), np.zeros(len(world))
    fps = manifest['fps']
    for lo, hi in torso_support_intervals(eligible, support['state'], fps):
        near = np.flatnonzero(core_height[lo:hi] < .052)
        if len(near) < round(.25 * fps):
            continue
        clearance[lo:hi] = 1.
        first = lo + near[0]
        contact[first:hi] = np.clip((np.arange(first, hi) - first + 1) / 4, 0, 1)
    if not clearance.any():
        raise NoSupportedRoll('No sustained low, horizontal torso interval with two free feet.')
    # The trunk can tilt while the actor rolls across a shoulder. Carry the
    # clearance constraint between adjacent body supports if the intervening
    # mesh is still low and intersects the floor. Do not extend torso contact.
    locked_feet = (support['state'] > 0).any(axis=1)
    for lo, hi in runs(clearance == 0):
        if lo == 0 or hi == len(clearance) or locked_feet[lo:hi].any():
            continue
        brief = hi - lo <= round(.12 * fps)
        low_roll = (hi - lo <= round(.27 * fps) and (core_height[lo:hi] < .12).all()
                    and height[lo:hi].min() < -.008)
        if brief or low_roll:
            clearance[lo:hi] = 1.

    observed = load(body/'observations.json')
    dense = load(face_path) if face_path else []
    assert [r['frame'] for r in observed] == params['source_frames'].tolist()
    assert not dense or [r['frame'] for r in dense] == params['source_frames'].tolist()
    pixel_ids = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    joint_ids = [13, 41, 14, 42, 15, 43, 68, 73, 69, 74, 70, 75]
    uv = np.asarray([row['xy'] for row in observed])[:, pixel_ids]
    score = np.asarray([row['scores'] for row in observed])[:, pixel_ids]
    confidence = np.clip((score - 2.4) / 3, 0, 1)
    face_points = np.zeros((len(world), 4, 2))
    face_rotation = np.repeat(np.eye(3)[None], len(world), axis=0)
    face_confidence = np.zeros(len(world))
    face_local = np.vstack([native['face_local'], native['offsets'][10:12]])
    if face_path:
        canonical = np.load(face_path.with_name('canonical.npy'))
        canonical = np.vstack([canonical[1], canonical[152], canonical[[263, 362]].mean(0),
                               canonical[[33, 133]].mean(0)])
        covariance = (face_local - face_local.mean(0)).T @ (canonical - canonical.mean(0))
        u, _, vh = np.linalg.svd(covariance)
        face_basis = u @ np.diag([1., 1., np.sign(np.linalg.det(u @ vh))]) @ vh
        face_forward = face_basis[:, 2]
    else:
        eyes = face_local[2:].mean(0)
        face_forward = np.cross(face_local[2]-face_local[3], eyes-face_local[1])
        if face_forward @ (face_local[0]-eyes) < 0:
            face_forward = -face_forward
        face_forward /= np.linalg.norm(face_forward)
    accepted_faces = visible_pose.get('accepted_faces')
    for i, row in enumerate(dense):
        if row['detected'] and row['facing'] > .34 and (accepted_faces is None or row['frame'] in accepted_faces):
            landmarks = np.asarray(row['points'])
            face_points[i] = [landmarks[1], landmarks[152], landmarks[[263, 362]].mean(0),
                              landmarks[[33, 133]].mean(0)]
            face_rotation[i] = np.asarray(row['rotation_camera']) @ face_basis.T
            face_confidence[i] = np.clip((row['facing'] - .34) / .45, 0, 1)

    # These observations are read from the video independently of the fitted mesh.
    pins = []
    palm_roll = []
    frame_index = {frame: i for i, frame in enumerate(params['source_frames'].tolist())}
    for entry in annotated:
        joint = names.index(entry['joint'])
        cols = np.flatnonzero(bones == joint)
        if not len(cols):
            raise ValueError(f"Missing contact surface for {entry['joint']}")
        track = entry['positions']
        frames = np.asarray([frame_index[row[0]] for row in track], dtype=int)
        if not free[frames].all():
            raise ValueError('A labeled roll contact overlaps an established foot lock.')
        pins.append((joint, cols, frames, np.asarray([row[1:] for row in track])))
        roll = entry.get('palm_roll', [])
        if joint in (15, 43) and roll:
            label = names[joint]
            digits = [j for j, name in enumerate(names)
                      if name.startswith(label) and name.endswith('3') and not name.endswith('Thumb3')]
            digit_cols = np.flatnonzero(np.isin(bones, digits))
            if len(digit_cols):
                roll_frames = np.asarray([frame_index[row[0]] for row in roll], dtype=int)
                palm_roll.append((cols, digit_cols, roll_frames, np.asarray([row[1] for row in roll])))
    visible_joints = []
    for entry in visible_pose.get('screen_joints', []):
        joint = names.index(entry['joint'])
        frames = np.asarray([frame_index[row[0]] for row in entry['positions']], dtype=int)
        visible_joints.append((joint, frames, np.array([row[1:] for row in entry['positions']])))
    opening_evidence = []
    for entry in visible_pose.get('opening_upper_body', []):
        joint = names.index(entry['joint'])
        frames = np.asarray([frame_index[row[0]] for row in entry['positions']], dtype=int)
        opening_evidence.append((joint, frames, np.array([row[1:] for row in entry['positions']])))
    skull_rows = visible_pose.get('skull_centers', [])
    skull_frames = np.array([frame_index[row[0]] for row in skull_rows], dtype=int)
    skull_target = np.asarray([row[1:] for row in skull_rows]).reshape(-1, 2)
    skull_points = vertices[0, weights[:, skin_names.index('Head')] > .85] - positions[0, 7]
    skull_points = skull_points @ world[0, 7, :3, :3]
    skull_center = np.percentile(skull_points, [8, 92], axis=0).mean(0)
    profile_rows = visible_pose.get('profile_directions', [])
    profile_frames = np.array([frame_index[row[0]] for row in profile_rows], dtype=int)
    profile_target = np.asarray([row[1:] for row in profile_rows]).reshape(-1, 2)
    back_frames = np.array([frame_index[frame] for frame in visible_pose.get('back_facing', [])], dtype=int)
    if accepted_faces is not None:
        corrections = Rotation.from_matrix(face_rotation @ world[:, 7, :3, :3].transpose(0, 2, 1)).as_rotvec()
        seedable = (face_confidence > .68) & (np.linalg.norm(corrections, axis=1) > .9)
        for frame in range(len(world)):
            nearby = np.flatnonzero(seedable & (np.abs(np.arange(len(world)) - frame) <= 3))
            if not len(nearby) or frame in back_frames or frame in profile_frames:
                continue
            anchor = nearby[np.argmin(abs(nearby-frame))]
            phase = 1. - abs(anchor-frame)/4.
            pose, translation = params['poses'][frame], params['translation'][frame]
            for joint, share in ((5, .18), (6, .36), (7, .94)):
                turn = Rotation.from_rotvec(corrections[anchor] * phase * share).as_matrix()
                set_world(pose, world_fk(pose, translation, native), joint, turn @ world[frame, joint, :3, :3], native)
    above_floor = []
    for entry in visible_pose.get('above_floor', []):
        joint = names.index(entry['joint'])
        frames = np.asarray([frame_index[row[0]] for row in entry['clearance_cm']], dtype=int)
        clearance_values = np.array([row[1] / 100. for row in entry['clearance_cm']])
        above_floor.append((joint, np.flatnonzero(bones == joint), frames, clearance_values))

    torch.set_num_threads(4)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
    q, t = tensor(params['poses']), tensor(params['translation'])
    parent = native['parents']
    offset, pre, post = (tensor(native[key]) for key in ('offsets', 'orient_parent_t', 'orient'))
    n, local = tensor(normal), tensor(local)
    floor_actor, body_contact = tensor(clearance), tensor(contact)
    face = tensor(face_local)
    face_orientation = tensor(face_rotation)
    detected_face, face_weight = tensor(face_points), tensor(face_confidence)
    position_frames = visible_pose.get('face_position_frames', [])
    valid_position = np.isin(params['source_frames'], position_frames)
    sparse_pixels = np.asarray([r['xy'] for r in observed])[:, [0, 31]]
    sparse_score = np.asarray([r['scores'] for r in observed])[:, [0, 31]].min(axis=1)
    precise_position = face_confidence > .28
    position_weight = tensor(valid_position * np.where(precise_position, 1., np.clip((sparse_score-3.9)/1.1, 0., .75)))
    face_position = tensor(np.where(precise_position[:, None, None], face_points[:, :2], sparse_pixels))
    target, confidence = tensor(uv), tensor(confidence)
    focal, center = manifest['focal_px'], tensor(np.asarray(manifest['image_size'])/2)
    selected = [1, 3, 4, 5, 6, 7, 13, 14, 15, 41, 42, 43, 68, 69, 70, 73, 74, 75]
    selection = {j: x for x, j in enumerate(selected)}
    needed = set(bones.tolist() + joint_ids + selected)
    for j in tuple(needed):
        while j > 0:
            j = int(parent[j])
            needed.add(j)
    all_bones = sorted(needed)
    indices = {j: i for i, j in enumerate(all_bones)}
    patch = [indices[x] for x in bones]
    active = np.repeat(clearance[:, None], len(selected), axis=1)
    limit_penetration = clearance.copy()
    # Allow the upper chest and two neck joints to share a large, observed
    # heading correction. Transition out of a reliable face fit gradually.
    distance = np.abs(np.arange(len(world))[:, None] - np.arange(len(world))[None, :])
    reach = max(2, round(fps * (.20 if accepted_faces is not None else .50)))
    face_active = np.max(np.clip(1 - distance/reach, 0, 1) ** 1.5 * face_confidence, axis=1)
    for j in (4, 5, 6, 7, 13, 41):
        active[:, selection[j]] = np.maximum(active[:, selection[j]], face_active)
    if len(skull_frames):
        for j in (3, 4, 5, 6, 7):
            active[skull_frames, selection[j]] = 1.
    if not len(skull_frames) and (len(profile_frames) or len(back_frames)):
        known = np.concatenate((profile_frames, back_frames))
        reach = max(2, round(fps * .13))
        observed_heading = np.clip(1. - distance[:, known].min(axis=1)/reach, 0., 1.)
        for joint in (5, 6, 7):
            active[:, selection[joint]] = np.maximum(active[:, selection[joint]], observed_heading)
    for joint, frames, _ in opening_evidence:
        for edited in (3, 4, *({13: (13,), 14: (13, 14), 15: (13, 14),
                               41: (41,), 42: (41, 42), 43: (41, 42)}[joint])):
            active[frames, selection[edited]] = 1.
    for joint, _, frames, _ in pins:
        chain = {15: (13, 14, 15), 43: (41, 42, 43), 7: (4, 5, 6, 7)}[joint]
        phase = np.clip(1 - distance[:, frames].min(axis=1) / max(3, round(fps * .12)), 0, 1) * free
        limit_penetration = np.maximum(limit_penetration, phase)
        for j in chain:
            active[:, selection[j]] = np.maximum(active[:, selection[j]], phase)
    for joint, _, frames, _ in above_floor:
        phase = np.clip(1 - distance[:, frames].min(axis=1) / max(3, round(fps * .13)), 0, 1) * free
        for j in (4, 5, 6, joint):
            active[:, selection[j]] = np.maximum(active[:, selection[j]], phase)
    limits = tensor([.32, .41, .60, .65, .75, 1.50, .59, .59, .76, .59, .59, .76,
                     .35, .35, .35, .35, .35, .35])
    active = tensor(active)
    limit_penetration = tensor(limit_penetration)
    angles = torch.zeros((*active.shape, 3), dtype=q.dtype, requires_grad=True)
    root = torch.zeros_like(t, requires_grad=True)

    def projection(xyz):
        return xyz[..., :2] / xyz[..., 2:].clamp_min(.1) * focal + center

    def face_shape(pixel):
        midpoint = pixel[:, 2:].mean(1, keepdim=True)
        span = (pixel[:, 2] - pixel[:, 3]).norm(dim=1).clamp_min(7.)
        return (pixel - midpoint) / span[:, None, None]

    face_reference = face_shape(detected_face)
    original_image = projection(tensor(positions[:, joint_ids]))
    baseline_rate = np.linalg.norm(np.diff(world[:, 7, :3, :3], axis=0), axis=(1, 2))
    observed_rate = np.linalg.norm(np.diff(face_rotation, axis=0), axis=(1, 2))
    adjacent = np.minimum(face_confidence[:-1], face_confidence[1:]) > .55
    # When the face disappears the fit should not snap back to an incorrect
    # original heading. For a visible turn, allow the measured rate up to a
    # limit consistent with the neighboring observations in this capture.
    head_rate_limit = np.maximum(baseline_rate + .16, np.where(adjacent, np.minimum(observed_rate, .65), 0.))
    head_rate_limit = tensor(head_rate_limit * 30 / fps)

    def contact_loss(sample, heights):
        loss = sample.new_zeros(())
        for _, columns, frames, reference in pins:
            patch = sample[frames][:, columns]
            distance_to_ground = heights[frames][:, columns]
            weights = torch.softmax(-distance_to_ground / .008, dim=1)
            closest = (weights[..., None] * patch).sum(1)
            floor_error = (closest @ n - plane - .006) / .012
            image_error = (projection(closest) - tensor(reference)) / 9.
            loss = loss + .24 * floor_error.square().mean() + .10 * image_error.square().mean()
        for palm, fingers, frames, weight in palm_roll:
            base = heights[frames][:, palm].amin(dim=1)
            tips = heights[frames][:, fingers].amin(dim=1)
            # A flat observed palm supplies evidence for both contact patches.
            # When the hand peels off, the single-point constraint can pivot.
            loss = loss + .10 * (tensor(weight) * ((base - tips) / .014).square()).mean()
        return loss

    def visible_pose_loss(centers, heights):
        loss = heights.new_zeros(())
        for joint, frames, target in visible_joints:
            error = (projection(centers[joint][frames]) - tensor(target)) / 7.
            loss = loss + .12 * torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
        for joint, frames, target in opening_evidence:
            error = (projection(centers[joint][frames]) - tensor(target)) / 10.
            loss = loss + .19 * torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
        for _, columns, frames, target in above_floor:
            minimum = heights[frames][:, columns].amin(dim=1)
            loss = loss + .26 * (torch.relu(tensor(target) - minimum) / .016).square().mean()
        return loss

    def head_evidence_loss(centers, orientations):
        loss = t.new_zeros(())
        if len(skull_frames):
            center_3d = centers[7][skull_frames] + orientations[7][skull_frames] @ tensor(skull_center)
            offset = (projection(center_3d) - tensor(skull_target)) / 10.
            loss = loss + .76 * torch.nn.functional.smooth_l1_loss(offset, torch.zeros_like(offset))
        if len(profile_frames):
            forward = orientations[7][profile_frames] @ tensor(face_forward)
            profile = tensor(np.column_stack((profile_target * .96, np.full(len(profile_frames), -.28))))
            loss = loss + .88 * (forward - profile).square().mean()
        if len(back_frames):
            forward = orientations[7][back_frames] @ tensor(face_forward)
            loss = loss + .80 * torch.relu(.57 - forward[:, 2]).square().mean()
        return loss

    def evaluate():
        delta = angles.tanh() * limits[None, :, None] * active[..., None]
        move = root.tanh() * tensor([.16, .18, .50]) * floor_actor[:, None]
        update = rotation(delta)
        orientations = {0: torch.eye(3, dtype=q.dtype).expand(len(q), 3, 3)}
        centers = {0: torch.zeros_like(t)}
        for j in all_bones[1:]:
            p = int(parent[j])
            local_rot = q[:, j-1] @ update[:, selection[j]] if j in selection else q[:, j-1]
            orientations[j] = orientations[p] @ pre[j] @ local_rot @ post[j]
            centers[j] = t + move if j == 1 else centers[p] + orientations[p] @ offset[j]
        rot = torch.stack([orientations[j] for j in all_bones], dim=1)
        pos = torch.stack([centers[j] for j in all_bones], dim=1)
        sample = torch.einsum('nbij,nbj->nbi', rot[:, patch], local) + pos[:, patch]
        heights = sample @ n - plane
        lowest_torso = heights[:, near_core].amin(1)
        violation = torch.relu(.004 - heights)
        hard = 2.2 * (limit_penetration * (violation.amax(1)/.012).square()).mean()
        contact_fit = .9 * (body_contact * ((lowest_torso - .012)/.019).square()).mean()
        adjusted = projection(torch.stack([centers[j] for j in joint_ids], dim=1))
        error = (adjusted - target).norm(dim=-1)
        before = (original_image - target).norm(dim=-1)
        # Preserve an already visible match. A weaker landmark cannot pull a
        # whole limb over the body to reduce 2D error in an occluded view.
        reprojection = torch.relu(error - before - 1.25).square() * confidence
        image = .9 * (reprojection/7.).mean() + .45 * ((adjusted - original_image)/13.).square().mean()
        face_2d = projection(centers[7][:, None, :] + face[None] @ orientations[7].transpose(1, 2))
        facial = face_shape(face_2d) - face_reference
        facial_loss = (1.8 * (face_weight * facial.square().mean((1, 2))/.055).mean()
                       + 4.8 * (face_weight * (orientations[7] - face_orientation).square().mean((1, 2))).mean())
        position_error = (face_2d[:, :2] - face_position) / 7.
        position_loss = .66 * (position_weight * torch.nn.functional.smooth_l1_loss(
            position_error, torch.zeros_like(position_error), reduction='none').mean((1, 2))).mean()
        head_speed = orientations[7].diff(dim=0).norm(dim=(1, 2))
        head_transition = 1.5 * (torch.relu(head_speed - head_rate_limit)/.18).square().mean()
        regularization = (.17*(delta/.20).square().mean() + .17*(move/.12).square().mean()
                          + .6*(delta.diff(n=2, dim=0)/.07).square().mean()
                          + .6*(move.diff(n=2, dim=0)/.02).square().mean())
        return (hard + contact_fit + image + regularization + facial_loss + position_loss + head_transition
                + contact_loss(sample, heights) + visible_pose_loss(centers, heights)
                + head_evidence_loss(centers, orientations)), update, move, face_2d

    opt = torch.optim.LBFGS([angles, root], lr=.75, max_iter=460, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = evaluate()[0]
        loss.backward()
        return loss

    with torch.no_grad():
        baseline = evaluate()[3]
    opt.step(closure)
    with torch.no_grad():
        loss, update, move, after = evaluate()
        for j, index in selection.items():
            params['poses'][:, j-1] = (q[:, j-1] @ update[:, index]).numpy()
        params['translation'] = (t + move).numpy()
        report = dict(loss=float(loss), feet_locked_frames=np.flatnonzero(locked_feet).tolist(),
                      clearance_frames=np.flatnonzero(clearance).tolist(),
                      estimated_torso_contact_frames=np.flatnonzero(contact).tolist(),
                      dense_face_frames=np.flatnonzero(face_confidence).tolist(),
                      skull_observation_frames=skull_frames.tolist(),
                      profile_observation_frames=profile_frames.tolist(),
                      back_observation_frames=back_frames.tolist())
        if (face_weight > 0).any():
            for name, points in (('before', baseline), ('after', after)):
                report['dense_face_shape_error_'+name] = float(
                    ((face_shape(points) - face_reference)[face_weight > 0]).square().mean().sqrt())
    return params, core, report
