"""Use a visible, stationary palm patch to ground a short hand-supported pose."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference_pose.automatic_support import runs, smooth
from reference_pose.contact import between, two_bone
from reference_pose.grip import set_world, world_fk


ARMS = ((13, 14, 15), (41, 42, 43))
SIDES = ('Left', 'Right')


def palm_intervals(xy, scores, hand_height, side, fps, body_pixels, arm_length):
    hand = (91 if side == 0 else 112) + np.array([0, 5, 9, 13, 17])
    wrist, shoulder = 9 + side, 5 + side
    palm = smooth(np.median(xy[:, hand], axis=1), fps, .14)
    speed = np.linalg.norm(np.gradient(palm, axis=0), axis=1) * fps / body_pixels
    extended_down = xy[:, wrist, 1] - xy[:, shoulder, 1] > .19 * body_pixels
    visible = (scores[:, wrist] > 3.) & (np.count_nonzero(scores[:, hand] > 3., axis=1) >= 4)
    floor_close = (hand_height > -.28 * arm_length) & (hand_height < .10 * arm_length)
    active = visible & extended_down & floor_close & (speed < .29)
    return [(lo, hi) for lo, hi in runs(active) if hi - lo >= max(4, round(.15 * fps))]


def pixels(points, focal, center):
    return points[..., :2] / points[..., 2, None] * focal + center


def peak_local_step(poses):
    steps = poses[1:] @ poses[:-1].swapaxes(-1, -2)
    return np.degrees(Rotation.from_matrix(steps.reshape(-1, 3, 3)).magnitude()).max()


def fit_interval(poses, translations, source, baseline, arm, lo, hi, offsets, turns):
    upper, lower, hand = arm
    candidate = poses.copy()
    start, stop = max(0, lo - 3), min(len(poses), hi + 3)
    wrist_goals, reaches = [], []
    for frame in range(start, stop):
        nearest = int(np.clip(frame, lo, hi - 1))
        weight = 1 - abs(frame - nearest) / 4
        weight = weight * weight * (3 - 2 * weight)
        current = world_fk(candidate[frame], translations[frame], source)
        shoulder, elbow, wrist = current[[upper, lower, hand], :3, 3]
        target = wrist + weight * offsets[nearest - lo]
        u, l, _, reached, _ = two_bone(shoulder, elbow, wrist, target,
                                      current[upper, :3, :3], current[lower, :3, :3])
        set_world(candidate[frame], current, upper, u, source)
        current = world_fk(candidate[frame], translations[frame], source)
        set_world(candidate[frame], current, lower, l, source)
        current = world_fk(candidate[frame], translations[frame], source)
        palm_turn = Rotation.from_rotvec(weight * turns[nearest - lo]).as_matrix()
        set_world(candidate[frame], current, hand, palm_turn @ baseline[frame, hand, :3, :3], source)
        if lo <= frame < hi:
            wrist_goals.append(reached)
            reaches.append(np.linalg.norm(reached - target))
    check = slice(max(0, start - 1), min(len(poses), stop + 1))
    original = poses[check, upper-1:hand]
    trial = candidate[check, upper-1:hand]
    return candidate, np.array(wrist_goals), max(reaches), peak_local_step(trial) - peak_local_step(original)


def refine(folder):
    report = {'applied': [], 'rejected': []}
    poses_path = folder / 'final_parameters.npz'
    with np.load(poses_path, allow_pickle=False) as archive:
        data = dict(archive)
    with np.load(folder / 'native_cache.npz', allow_pickle=False) as archive:
        source = dict(archive)
    with np.load(folder / 'support.npz', allow_pickle=False) as support:
        normal = support['ground_normal']
        floor = float(support['ground_offset'])
    rows = json.loads((folder / 'observations.json').read_text(encoding='utf-8'))
    xy = np.array([row['xy'] for row in rows])
    scores = np.array([row['scores'] for row in rows])
    if len(xy) != len(data['poses']) or xy.shape[1] < 133:
        return report
    with np.load(folder / 'solved' / 'geometry.npz', allow_pickle=False) as geometry:
        vertices = geometry['vertices_camera']
    names = json.loads((folder / 'skin_joint_names.json').read_text(encoding='utf-8'))
    joint_names = json.loads((folder / 'joint_names.json').read_text(encoding='utf-8'))
    with np.load(folder / 'skinning.npz', allow_pickle=False) as skin:
        weights = skin['weights']
    meta = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    fps = float(meta['fps'])
    focal, center = float(meta['focal_px']), np.asarray(meta['image_size']) / 2
    body_pixels = max(1., np.median(
        np.linalg.norm(xy[:, [5, 6]].mean(1) - xy[:, [11, 12]].mean(1), axis=1)
        + np.linalg.norm(xy[:, 11:13] - xy[:, 13:15], axis=2).mean(1)
        + np.linalg.norm(xy[:, 13:15] - xy[:, 15:17], axis=2).mean(1)
    ))
    poses = data['poses'].copy()
    translations = data['translation']
    baseline = np.array([world_fk(pose, trans, source) for pose, trans in zip(poses, translations)])
    for side, (upper, lower, hand) in enumerate(ARMS):
        label = SIDES[side]
        columns = [j for j, name in enumerate(names) if name.startswith(label + 'Hand')]
        if not columns:
            continue
        vertices_for_hand = np.flatnonzero(weights[:, columns].sum(1) > .75)
        if len(vertices_for_hand) < 16:
            continue
        patch = vertices[:, vertices_for_hand]
        heights = patch @ normal - floor
        lowest = heights.min(1)
        patch_floor = np.quantile(heights, .08, axis=1)
        arm_length = np.linalg.norm(source['offsets'][lower]) + np.linalg.norm(source['offsets'][hand])
        intervals = palm_intervals(xy, scores, patch_floor, side, fps, body_pixels, arm_length)
        for lo, hi in intervals:
            info = {'side': label.lower(), 'start': int(lo), 'end': int(hi - 1)}
            if lowest[lo:hi].min() > -.012:
                continue
            active = np.arange(lo, hi)
            hand_start = 91 if side == 0 else 112
            chain = xy[lo:hi, hand_start + np.array([0, 9, 12])]
            spacing = np.linalg.norm(chain[:, 1] - chain[:, 0], axis=1)
            extension = np.linalg.norm(chain[:, 2] - chain[:, 0], axis=1) / np.maximum(spacing, 1.)
            turns = np.zeros((len(active), 3))
            knuckles = [label+'Hand'+digit+'2' for digit in ('Middle', 'Index', 'Pinky')]
            if np.median(extension) > 1.65 and all(name in joint_names for name in knuckles):
                middle, index, pinky = [joint_names.index(name) for name in knuckles]
                joints = baseline[lo:hi, :, :3, 3]
                normals = np.cross(joints[:, middle] - joints[:, hand], joints[:, index] - joints[:, pinky])
                for i, direction in enumerate(normals):
                    if np.linalg.norm(direction) < 1e-6:
                        continue
                    target = normal if direction @ normal >= 0 else -normal
                    turns[i] = Rotation.from_matrix(between(direction, target)).as_rotvec()
                turns = smooth(turns, fps, .13)
            before = baseline[lo:hi, hand, :3, 3]
            reference = xy[lo:hi, 9 + side]
            reprojection_before = np.linalg.norm(pixels(before, focal, center) - reference, axis=1)
            for fraction in (1., .75, .5, .25):
                rotation = Rotation.from_rotvec(fraction * turns).as_matrix()
                rotated = (patch[active] - before[:, None]) @ rotation.swapaxes(-1, -2) + before[:, None]
                height = rotated @ normal - floor
                points = np.array([np.median(p[hs <= np.quantile(hs, .08)], axis=0)
                                   for p, hs in zip(rotated, height)])
                contact_points = points - (points @ normal - floor)[:, None] * normal
                anchor = np.median(contact_points, axis=0)
                offsets = .35 * fraction * (anchor - contact_points)
                offsets += fraction * (.003 - height.min(1))[:, None] * normal
                if np.linalg.norm(offsets, axis=1).max() > .33 * arm_length:
                    continue
                candidate, after, reach, step = fit_interval(
                    poses, translations, source, baseline, ARMS[side], lo, hi, offsets, fraction * turns)
                reprojection_after = np.linalg.norm(pixels(after, focal, center) - reference, axis=1)
                increase = float(np.median(reprojection_after - reprojection_before))
                info.update(reach_gap_mm=float(reach * 1000),
                            wrist_reprojection_max_px=float(reprojection_after.max()),
                            wrist_reprojection_increase_median_px=increase,
                            local_step_increase_deg=float(step))
                if (reach < .006 and reprojection_after.max() <= max(16., .065 * body_pixels)
                        and increase <= max(8., .038 * body_pixels) and step <= 12):
                    break
            else:
                report['rejected'].append(dict(info, reason='reach, reprojection, or rotation continuity'))
                continue
            poses = candidate
            report['applied'].append(dict(info, correction_fraction=fraction,
                                          max_penetration_before_mm=float(-lowest[active].min() * 1000),
                                          max_adjustment_mm=float(np.linalg.norm(after - before, axis=1).max() * 1000)))
    if report['applied']:
        data['poses'] = poses
        temporary = poses_path.with_name('final_parameters.palm.tmp.npz')
        np.savez_compressed(temporary, **data)
        os.replace(temporary, poses_path)
    return report


if __name__ == '__main__':
    folder = Path(os.environ['MHA_JOB_DIR']) / 'demo' / os.environ.get('MHA_REFERENCE_CLIP', 'body')
    result = refine(folder)
    (folder / 'palm_support_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
