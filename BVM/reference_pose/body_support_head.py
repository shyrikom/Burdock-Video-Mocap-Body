"""Cross-check a head pose with independent body landmarks and the silhouette."""

import json

import cv2
import numpy as np
from reference_pose.native_files import read_gray


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def evidence(body, masks, dense, pose):
    observations = read(body/'observations.json')
    faces = read(dense) if dense else [{'frame': row['frame'], 'detected': False} for row in observations]
    with np.load(body/'solved/transforms.npz') as saved:
        world = saved['transforms']
    with np.load(body/'native_cache.npz') as saved:
        head_size = np.linalg.norm(saved['face_local'][0] - saved['face_local'][1])
    focal = float(read(body/'manifest.json')['focal_px'])
    assert [row['frame'] for row in observations] == [row['frame'] for row in faces]
    pose = dict(pose, skull_centers=[], profile_directions=[], accepted_faces=[], rejected_faces=[], back_facing=[])
    upper = {'LeftArm': 5, 'RightArm': 6, 'LeftForeArm': 7, 'RightForeArm': 8,
             'LeftHand': 9, 'RightHand': 10}
    upper_tracks = {joint: [] for joint in upper}
    first_roll = min(pose['face_position_frames'], default=observations[0]['frame'])
    for i, (body_row, face_row) in enumerate(zip(observations, faces)):
        frame = int(body_row['frame'])
        xy, confidence = np.asarray(body_row['xy']), np.asarray(body_row['scores'])
        if masks and frame < first_roll:
            for joint, point in upper.items():
                if confidence[point] >= (4.3 if point >= 7 else 3.9):
                    upper_tracks[joint].append([frame, *xy[point].tolist()])
        skull_guess = np.mean(xy[[0, 1, 2, 3, 4]], axis=0)
        radius = float(np.clip(1.06 * head_size * focal / world[i, 7, 2, 3], 12., 50.))
        if face_row['detected']:
            points = np.asarray(face_row['points'])
            displacement = np.linalg.norm(points[[1, 152]] - xy[[0, 31]], axis=-1)
            eye_span = np.linalg.norm(points[[33, 133]].mean(0) - points[[263, 362]].mean(0))
            threshold = max(5.5, .58 * eye_span + 2.)
            key = 'accepted_faces' if displacement.max() <= threshold and confidence[[0, 31]].min() > 3.7 else 'rejected_faces'
            pose[key].append(frame)
        if min(confidence[0], confidence[5], confidence[6]) < 3.2:
            continue
        away = skull_guess - xy[[5, 6]].mean(0)
        length = np.linalg.norm(away)
        if length < .75 * radius:
            continue
        away /= length
        screen_right = np.array([-away[1], away[0]])
        if (xy[1]-xy[2]) @ screen_right < -.18 * radius:
            pose['back_facing'].append(frame)
        ear = 3 + int(confidence[4] > confidence[3])
        other = 7 - ear
        projected_forward = xy[0] - xy[ear]
        forward_length = np.linalg.norm(projected_forward)
        if (confidence[0] > 4.6 and confidence[ear] > 5.1 and confidence[ear]-confidence[other] > 1.25
                and forward_length > .70 * radius and np.linalg.norm(xy[1]-xy[2]) < .58 * radius
                and frame not in pose['accepted_faces']):
            direction = projected_forward / forward_length
            pose['profile_directions'].append([frame, *direction.tolist()])
        elif (frame in pose['rejected_faces'] and frame not in pose['back_facing']
              and min(confidence[0], confidence[ear]) > 4.0 and forward_length > .42 * radius
              and np.linalg.norm(xy[1]-xy[2]) < .29 * radius):
            direction = projected_forward / forward_length
            pose['profile_directions'].append([frame, *direction.tolist()])
        if masks:
            mask_path = masks/f'{i:04d}.png'
            if not mask_path.is_file():
                continue
            mask = read_gray(mask_path)
            if mask is None:
                continue
            y, x = np.where(mask > 0)
            points = np.c_[x, y]
            offsets = points - skull_guess
            selected = points[(np.linalg.norm(offsets, axis=1) < 1.55 * radius) &
                              ((offsets @ away) >= -.42 * radius)]
            if len(selected) < .6 * radius**2:
                continue
            lo, hi = np.percentile(selected, [9, 91], axis=0)
            if (hi - lo).min() >= .55 * radius:
                pose['skull_centers'].append([frame, *((lo + hi) / 2).tolist()])
    back = set(pose['back_facing'])
    pose['back_facing'] = sorted(frame for frame in back
                                 if any({start, start+1, start+2}.issubset(back) for start in range(frame-2, frame+1)))
    pose['opening_upper_body'] = [dict(joint=joint, positions=rows) for joint, rows in upper_tracks.items() if rows]
    return pose
