"""Identify supported body rolls from visible landmarks and native geometry."""

import json

import numpy as np

from .automatic_support import runs


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def project(points, focal, center):
    return points[..., :2] * focal / points[..., 2:] + center


def torso_support_intervals(eligible, state, fps):
    """Bridge short occlusions of the feet inside independently low torso motion."""
    free = (state == 0).all(axis=1)
    eligible = np.asarray(eligible, dtype=bool)
    stable = free & eligible
    unknown = (state < 0).any(axis=1) & (state <= 0).all(axis=1)
    for first, end in runs(unknown & eligible):
        if (first > 0 and end < len(state) and end - first <= max(1, round(.10 * fps))
                and stable[first - 1] and stable[end]):
            stable[first:end] = True
    return runs(stable)


def observed_roll(body):
    report = {'contacts': [], 'pose': {'screen_joints': [], 'above_floor': [], 'face_position_frames': []}}
    manifest = read(body / 'manifest.json')
    skin_names = read(body / 'skin_joint_names.json')
    joint_names = read(body / 'joint_names.json')
    names = np.asarray(skin_names)[np.load(body / 'skinning.npz')['weights'].argmax(axis=1)]
    vertices = np.load(body / 'solved/geometry.npz')['vertices_camera']
    world = np.load(body / 'solved/transforms.npz')['transforms'][..., :3, 3]
    support = np.load(body / 'support.npz')
    normal, level = support['ground_normal'], float(support['ground_offset'])
    free = (support['state'] == 0).all(axis=1)
    height = vertices @ normal - level
    torso_ids = np.isin(names, ['Hips', 'Spine1', 'Spine2', 'Chest', 'LeftShoulder', 'RightShoulder'])
    torso_height = height[:, torso_ids].min(axis=1)
    spine = world[:, [13, 41]].mean(axis=1) - world[:, [68, 73]].mean(axis=1)
    tilt = np.abs(spine @ normal) / np.maximum(np.linalg.norm(spine, axis=1), 1.e-6)
    fps = float(manifest['fps'])
    lying = (tilt < .55) & (torso_height < .15)
    approaches = np.zeros(len(world), bool)
    core = np.zeros(len(world), bool)
    for start, end in torso_support_intervals(lying, support['state'], fps):
        if end - start >= max(5, round(.25 * fps)) and torso_height[start:end].min() < .045:
            approaches[max(0, start - round(.29 * fps)):start+round(.15 * fps)] = True
            core[start:end] = True
    if not core.any():
        return report

    rows = read(body / 'observations.json')
    frames = np.asarray([row['frame'] for row in rows])
    xy = np.asarray([row['xy'] for row in rows])
    scores = np.asarray([row['scores'] for row in rows])
    if len(frames) != len(world) or xy.shape[1] < 133:
        return report
    report['pose']['face_position_frames'] = frames[core].tolist()
    focal, center = manifest['focal_px'], np.asarray(manifest['image_size']) / 2
    head = world[:, joint_names.index('Head')]
    head_surface = height[:, names == 'Head'].min(axis=1)
    head_above = {}
    for side, label in enumerate(('Left', 'Right')):
        hand = 91 + 21 * side
        tips = hand + np.array([8, 12, 16, 20])
        fingertips = np.median(xy[:, tips], axis=1)
        visible = (scores[:, tips] > 3.8).sum(axis=1) == 4
        wrist, elbow, shoulder = 9 + side, 7 + side, 5 + side
        forearm = np.linalg.norm(xy[:, wrist] - xy[:, elbow], axis=1)
        reliable_arm = (np.min(scores[:, [wrist, elbow]], axis=1) >= 3.8) & (scores[:, shoulder] > 3.4)
        hand_surface = height[:, np.char.startswith(names, label + 'Hand')].min(axis=1)
        near = (hand_surface < .05) & (hand_surface > -.075)
        sleeve = xy[:, wrist, 1] - xy[:, elbow, 1]
        visible &= reliable_arm & (forearm > 12)
        # A hand falling through the floor may also look close. Require a
        # stationary image patch and an independently observed roll phase.
        shifts = np.linalg.norm(np.diff(fingertips, axis=0), axis=1)
        stationary = (np.r_[np.inf, shifts] < .13 * forearm) | (np.r_[shifts, np.inf] < .13 * forearm)
        first_support = approaches & near & (sleeve > .50 * forearm)
        hand_center = world[:, joint_names.index(label+'Hand')]
        hand_floor = hand_center - ((hand_center @ normal - level)[:, None]) * normal
        projected_floor = project(hand_floor, focal, center)
        near_floor_image = np.abs(projected_floor[:, 1] - xy[:, wrist, 1]) < .50 * forearm
        later_support = (core & ~approaches & near_floor_image & (abs(sleeve) < .46 * forearm)
                         & (hand_surface > -.025) & (hand_surface < .15))
        active = free & visible & stationary & (first_support | later_support)
        for start, end in runs(active):
            if end - start < max(3, round(.10 * fps)):
                continue
            span = np.arange(start, end)
            palm_patch = .55 * fingertips[span] + .45 * xy[span, hand]
            palm_axis = fingertips[span] - xy[span, hand]
            length = np.linalg.norm(palm_axis, axis=1)
            flat = np.clip((.50 - np.abs(palm_axis[:, 1]) / np.maximum(length, 1.)) / .38, 0., 1.)
            report['contacts'].append(dict(joint=label+'Hand', positions=np.c_[frames[span], palm_patch].tolist(),
                                           palm_roll=np.c_[frames[span], flat].tolist()))
            report['pose']['screen_joints'].append(dict(joint=label+'ForeArm',
                                                       positions=np.c_[frames[span], xy[span, elbow]].tolist()))
            head_floor = head[span] - ((head[span] @ normal - level)[:, None]) * normal
            floor_pixel = project(head_floor, focal, center)
            up_pixel = project(head_floor + .1 * normal, focal, center) - floor_pixel
            normal_screen = up_pixel / np.linalg.norm(up_pixel, axis=1, keepdims=True)
            # Nose/chin observations can safely veto an early skull plant
            # when both are comfortably above the nearby image floor.
            face = xy[span][:, [0, 31]]
            gap = ((face - floor_pixel[:, None]) * normal_screen[:, None]).sum(axis=-1).min(axis=1)
            gap *= .1 / np.linalg.norm(up_pixel, axis=1)
            clearance = np.clip(gap - .12, 0., .11)
            reliable = first_support[span] & (scores[span][:, [0, 31]].min(axis=1) > 3.8) & (gap > .14)
            for index, limit in zip(span[reliable], clearance[reliable]):
                if head_surface[index] < limit:
                    source_frame = int(frames[index])
                    head_above[source_frame] = max(head_above.get(source_frame, 0.), float(limit*100))
    if head_above:
        report['pose']['above_floor'].append(dict(joint='Head', clearance_cm=sorted(head_above.items())))
    return report
