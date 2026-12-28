"""Keep a loaded toe on the plane as the knees lift into arm-supported motion."""

import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mha_reference.paths import ENGINE
from pipeline.refine_arm_reappearance import archive, read
from reference_pose.automatic_support import runs
from reference_pose.contact import between
from reference_pose.grip import set_world, world_fk
from reference_pose.knee_floor import LEG_CHAINS
from reference_pose.resting_body import project


def toe_windows(state, palms, knee_release, points, scores, positions, normal, length, fps):
    """Find rolling toes during continuous hand support and visible knee lift."""
    torso = positions[:, 4]-positions[:, 1]
    near_horizontal = abs(torso@normal) < .48*np.linalg.norm(torso, axis=1)
    paired_contact = palms.all(1)&near_horizontal
    for side, (_, knee, ankle) in enumerate(LEG_CHAINS):
        toe, heel = points[:, 17+3*side], points[:, 19+3*side]
        pitch = (positions[:, ankle]-positions[:, ankle+1])@normal
        for start, end in runs((state[:, side] == 1)&paired_contact):
            if end-start < max(3, round(.14*fps)) or end >= len(state):
                continue
            anchor = end-1
            if not any(0 <= anchor-frame <= .23*fps for frame in knee_release):
                continue
            reference = np.median(toe[max(start, end-4):end], axis=0)
            shoe = float(np.linalg.norm(toe[anchor]-heel[anchor]))
            if shoe < 15:
                continue
            stop = end
            for i in range(end, min(len(state), end+max(3, round(.32*fps)))):
                if not (state[i, side] == 0 and paired_contact[i] and pitch[i] > .11*length
                        and (positions[i, knee]-positions[anchor, knee])@normal > .02*length
                        and scores[i, 17+3*side] >= 3.2 and abs(toe[i, 1]-reference[1]) < .20*shoe
                        and toe[i, 1]-heel[i, 1] > .62*shoe
                        and np.linalg.norm(toe[i]-toe[i-1]) < .40*shoe):
                    break
                stop = i+1
            if stop-end >= 2:
                yield side, end, stop


def refine(body):
    knee_report = body/'knee_floor_report.json'
    palm_report = body/'open_palm_support_report.json'
    if not knee_report.is_file() or not palm_report.is_file():
        return {'applied': []}
    knees, hands = read(knee_report)['applied'], read(palm_report)['applied']
    if not knees or len({row['side'] for row in hands}) != 2:
        return {'applied': []}
    params = archive(body/'final_parameters.npz')
    frames = params['source_frames']
    knees = [int(np.searchsorted(frames, row['end'])) for row in knees]
    palms = np.zeros((len(frames), 2), bool)
    for row in hands:
        palms[row['start']:row['end']+1, int(row['side'] == 'right')] = True
    support = archive(body/'support.npz')
    motion = archive(body/'solved/transforms.npz')
    geometry = archive(body/'solved/geometry.npz')
    native = archive(body/'native_cache.npz')
    manifest = read(body/'manifest.json')
    observations = read(body/'observations.json')
    xy = np.asarray([row['xy'] for row in observations])
    scores = np.asarray([row['scores'] for row in observations])
    n, floor, states = support['ground_normal'], float(support['ground_offset']), support['state']
    w, mesh = motion['transforms'], geometry['vertices_camera']
    pos = w[..., :3, 3]
    length = np.median(np.linalg.norm(np.diff(pos[:, LEG_CHAINS[0]], axis=1), axis=-1).sum(1))
    focal, center, fps = manifest['focal_px'], np.asarray(manifest['image_size'])/2, manifest['fps']
    windows = list(toe_windows(states, palms, knees, xy, scores, pos, n, length, fps))
    if not windows:
        return {'applied': []}

    sys.path.insert(0, str(ENGINE))
    from reference_pose.native_surface import decoder, save_result, surface
    runtime = decoder(ENGINE, params, native)
    report = []
    for side, lo, hi in windows:
        label = ('left', 'right')[side]
        _, knee, ankle = LEG_CHAINS[side]
        ids = support['toe_'+label]
        if not len(ids):
            continue
        stop = min(len(frames), hi+max(2, round(.14*fps)))
        keys = np.arange(lo, stop)
        clearance = (mesh[keys][:, ids]@n-floor).min(1)
        contact_height = max(.004, float((mesh[lo-1, ids]@n-floor).min()))
        fade = np.clip(1.-(keys-hi+1)/max(3., .16*fps), 0., 1.)
        fade *= fade*(3.-2.*fade)
        drop = np.clip(clearance-contact_height, 0., .09*length)*fade
        drop[states[keys, side]!=0] = 0.
        poses = params['poses'][keys].copy()
        for j, i in enumerate(keys):
            vector = pos[i, ankle]-pos[i, knee]
            vertical = vector@n-drop[j]
            tangent = vector-n*(vector@n)
            horizontal = np.linalg.norm(tangent)
            if horizontal < 1.e-6 or abs(vertical) >= np.linalg.norm(vector):
                continue
            direction = n*vertical+tangent*np.sqrt(max(0., vector@vector-vertical*vertical))/horizontal
            pose, offset = poses[j], params['translation'][i]
            set_world(pose, world_fk(pose, offset, native), knee, between(vector, direction)@w[i,knee,:3,:3], native)
            for node in (ankle, ankle+1):
                set_world(pose, world_fk(pose, offset, native), node, w[i,node,:3,:3], native)
        vertices, joints, fitted = surface(runtime, poses, params['translation'][keys])
        hold = slice(0, hi-lo)
        after = (vertices[:, ids]@n-floor).min(1)
        foot = support['sole_'+label]
        other = support['sole_'+('right' if side == 0 else 'left')]
        shift = np.linalg.norm(vertices[:, other]-mesh[keys][:, other], axis=-1).max()
        knee_error = np.linalg.norm(project(fitted[:, knee, :3, 3], focal, center)
                                    - project(w[keys, knee, :3, 3], focal, center), axis=-1).max()
        original = w[lo-1:stop, knee, :3, :3]
        revised = np.concatenate((original[:1], fitted[:, knee, :3, :3]))
        base_step, new_step = [np.degrees(Rotation.from_matrix(
            turns[1:]@turns[:-1].transpose(0, 2, 1)).magnitude()).max() for turns in (original, revised)]
        if (after[hold].max() > min(.014, clearance[hold].max()-.005)
                or (vertices[:, foot]@n-floor).min() < -.002 or shift > .0002 or knee_error > 1.
                or new_step-base_step > 4.*30./fps):
            continue
        params['poses'][keys] = poses
        mesh[keys], geometry['joints_camera'][keys], w[keys] = vertices, joints, fitted
        report.append(dict(side=label, start=int(frames[lo]), end=int(frames[hi-1]),
                           toe_height_mm=(float(clearance[hold].max()*1000), float(after[hold].max()*1000)),
                           knee_step_deg=(float(base_step), float(new_step)), knee_shift_px=float(knee_error),
                           other_sole_shift_mm=float(shift*1000)))
    if report:
        save_result(body, params, geometry, motion)
    return {'applied': report}


if __name__ == '__main__':
    body = Path(os.environ['MHA_JOB_DIR'])/'demo'/os.environ.get('MHA_REFERENCE_CLIP', 'body')
    (body/'bearing_toes_report.json').write_text(json.dumps(refine(body), indent=2), encoding='utf8')
