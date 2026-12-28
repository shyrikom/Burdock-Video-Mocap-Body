"""Check hand clearance during an inversion on an already fitted floor."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mha_reference.paths import ENGINE
from reference_pose.arm_reappearance import angular_steps
from reference_pose.arm_visibility import ARM_CHAINS, forearm_inside_torso, torso_faces
from reference_pose.automatic_support import runs, smooth
from reference_pose.contact import between, normalize
from reference_pose.grip import set_world, world_fk


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def visible_palm_intervals(xy, confidence, side, fps, size, eligible):
    wrist = xy[:, 9+side]
    tip_ids = (91, 112)[side] + np.array([8, 12, 16, 20])

    def speed(points):
        return np.linalg.norm(np.gradient(smooth(points, fps, .15), axis=0), axis=1)*fps/size

    wrist_speed = speed(wrist)
    visible = eligible & (confidence[:, 9+side] > 3.35)
    cores = [(lo, hi) for lo, hi in runs(visible & (wrist_speed < .45))
             if hi-lo >= max(4, round(.12*fps))]
    if not cores or xy.shape[1] <= tip_ids[-1]:
        return [(lo, hi, lo, hi) for lo, hi in cores]
    # The wrist can rock over the same contact point during load and release.
    # Only a nearby, independently visible fingertip patch can extend a hold.
    tips = np.median(xy[:, tip_ids], axis=1)
    patch = visible & ((confidence[:, tip_ids] > 3.35).sum(1) >= 3)
    patch &= (speed(tips) < .52) & (wrist_speed < 1.1)
    patch &= (tips[:, 1] > wrist[:, 1]) & (np.linalg.norm(tips-wrist, axis=1) < .13*size)
    extension = max(1, round(.10*fps))
    holds = []
    for i, (lo, hi) in enumerate(cores):
        begin, end = lo, hi
        observed_tips = tips[lo:hi][(confidence[lo:hi, tip_ids] > 3.35).sum(1) >= 3]
        if len(observed_tips) >= 3:
            anchor = np.median(observed_tips, axis=0)
            matching = patch & (np.linalg.norm(tips-anchor, axis=1) < .045*size)
            left = max(holds[-1][1] if holds else 0, lo-extension)
            right = min(cores[i+1][0] if i+1<len(cores) else len(wrist), hi+extension)
            while begin > left and matching[begin-1]:
                begin -= 1
            while end < right and matching[end]:
                end += 1
        holds.append((begin, end, lo, hi))
    return holds


def paired_palm_intervals(xy, confidence, side, fps, size, eligible, clearances, own, other):
    tip_ids = (91, 112)[side] + np.array([8, 12, 16, 20])
    if not other or xy.shape[1] <= tip_ids[-1]:
        return []
    wrist = xy[:, 9+side]
    tips = np.median(xy[:, tip_ids], axis=1)
    visible = eligible & (confidence[:, 9+side] > 3.35) & ((confidence[:, tip_ids] > 3.35).sum(1) >= 3)
    visible &= (clearances > -.09) & (clearances < .06)
    visible &= (tips[:, 1] > wrist[:, 1]) & (np.linalg.norm(tips-wrist, axis=1) < .13*size)
    companion = np.zeros(len(wrist), dtype=bool)
    for _, _, lo, hi in other:
        companion[lo:hi] = True
    for lo, hi, _, _ in own:
        visible[max(0, lo-1):hi+1] = False

    duration = max(3, round(.10*fps))
    holds = []
    for lo, hi in runs(visible):
        begin = lo
        while begin+duration <= hi:
            end = begin+duration
            patch = tips[begin:end]
            anchor = np.median(patch, axis=0)
            if (companion[begin:end].sum() >= (duration+1)//2
                    and np.linalg.norm(patch-anchor, axis=1).max() < .035*size):
                while end < hi and companion[end] and np.linalg.norm(tips[end]-anchor) < .035*size:
                    end += 1
                holds.append((begin, end))
                begin = end+1
            else:
                begin += 1
    return holds


def place_wrist(pose, translation, native, world, chain, target):
    upper, lower, hand = chain
    shoulder, elbow, wrist = world[list(chain), :3, 3]
    original_axis, axis = normalize(wrist-shoulder), normalize(target-shoulder)
    a, b = np.linalg.norm(elbow-shoulder), np.linalg.norm(wrist-elbow)
    distance = np.linalg.norm(target-shoulder)
    along = (a*a-b*b+distance*distance) / (2*distance)
    original_pole = (elbow-shoulder) - original_axis*((elbow-shoulder) @ original_axis)
    pole = normalize(between(original_axis, axis) @ original_pole)
    # Transport the same elbow plane when the wrist ray moves. Choosing a new
    # pole by projection can reverse it as a straight arm crosses the ray.
    goal = shoulder + axis*along + np.sqrt(max(0., a*a-along*along))*pole
    rotations = (between(elbow-shoulder, goal-shoulder) @ world[upper, :3, :3],
                 between(wrist-elbow, target-goal) @ world[lower, :3, :3],
                 world[hand, :3, :3])
    for joint, rotation in zip(chain, rotations):
        set_world(pose, world_fk(pose, translation, native), joint, rotation, native)


def ease_paired_contacts(targets, wrist, paired, clearances, normal, fps):
    """Carry a short palm placement correction into its approach and release."""
    width = max(1, round(.08 * fps))
    for lo, hi in paired:
        for edge, direction in ((lo, -1), (hi-1, 1)):
            correction = targets.get(edge, wrist[edge]) - wrist[edge]
            if not np.any(correction):
                continue
            for step in range(1, width+1):
                i = edge + step*direction
                if i < 0 or i >= len(wrist) or i in targets:
                    break
                t = 1. - step / (width+1)
                delta = correction * (t*t*(3.-2.*t))
                if clearances[i] + delta@normal < .003:
                    delta += (.003 - clearances[i] - delta@normal) * normal
                targets[i] = wrist[i] + delta


def refine(original, *, ease_contacts=True):
    manifest = read(original/'manifest.json')
    fps, focal = manifest['fps'], manifest['focal_px']
    center = np.asarray(manifest['image_size']) / 2
    native = archive(original/'native_cache.npz')
    params = archive(original/'final_parameters.npz')
    transforms = archive(original/'solved/transforms.npz')
    world = transforms['transforms']
    positions = world[..., :3, 3]
    geometry = archive(original/'solved/geometry.npz')
    mesh = geometry['vertices_camera']
    support = archive(original/'support.npz')
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    heights = mesh @ normal - floor
    rows = read(original/'observations.json')
    xy, confidence = (np.asarray([row[field] for row in rows]) for field in ('xy', 'scores'))
    size = np.median(np.linalg.norm(xy[:, [5, 6]].mean(1)-xy[:, [11, 12]].mean(1), axis=1)
                     + np.linalg.norm(xy[:, 11:13]-xy[:, 13:15], axis=2).mean(1)
                     + np.linalg.norm(xy[:, 13:15]-xy[:, 15:17], axis=2).mean(1))
    inverted = (positions[:, 4] - positions[:, 1]) @ normal < -.04
    names = read(original/'skin_joint_names.json')
    weights = archive(original/'skinning.npz')['weights']
    poses = params['poses'].copy()
    changed = np.zeros(len(world), dtype=bool)
    observed_holds = []
    eased_intervals = []

    def pixels(points):
        return points[..., :2] * focal / points[..., 2:] + center

    contact_inputs = []
    for side, chain in enumerate(ARM_CHAINS):
        label = ('Left', 'Right')[side]
        shoulder, elbow, hand = chain
        hand_columns = [j for j, name in enumerate(names) if name.startswith(label+'Hand')]
        ids = np.flatnonzero(weights[:, hand_columns].sum(1) > .75)
        clearances = heights[:, ids].min(1)
        observations = xy[:, 9+side]
        downward = xy[:, 9+side, 1]-xy[:, 5+side, 1] > .14*size
        eligible = inverted & downward & (clearances<.10) & (clearances>-.26)
        holds = visible_palm_intervals(xy, confidence, side, fps, size, eligible)
        contact_inputs.append((eligible, clearances, holds))

    for side, chain in enumerate(ARM_CHAINS):
        label = ('left', 'right')[side]
        shoulder, elbow, hand = chain
        observations = xy[:, 9+side]
        eligible, clearances, holds = contact_inputs[side]
        paired = paired_palm_intervals(xy, confidence, side, fps, size, eligible, clearances,
                                       holds, contact_inputs[1-side][2])
        pins = {}
        for begin, end, lo, hi in holds:
            anchor = np.median(observations[lo:hi], axis=0)
            pins.update((i, anchor) for i in range(begin, end))
            observed_holds.append(dict(side=label, frames=params['source_frames'][begin:end].tolist(),
                                       wrist_core=params['source_frames'][lo:hi].tolist()))
        for lo, hi in paired:
            anchor = np.median(observations[lo:hi], axis=0)
            pins.update((i, anchor) for i in range(lo, hi))
            observed_holds.append(dict(side=label, frames=params['source_frames'][lo:hi].tolist(),
                                       wrist_core=[], evidence='visible_fingertips_with_companion_support'))
        paired_frames = {i for lo, hi in paired for i in range(lo, hi)}
        lift = np.where(clearances < -.002, .003-clearances, 0.)
        # Ease only the onset of the clearance correction at contact.
        neighbor = np.maximum(np.r_[0., lift[:-1]], np.r_[lift[1:], 0.])
        lift = np.maximum(lift, .36*neighbor)
        for i in pins:
            lift[i] = .003-clearances[i]
        # Allow more lateral correction when a hand has independently
        # observed stationary holds. Keep the same bound through the seam.
        cap = .12 if holds else .04
        wrist = positions[:, hand]
        targets = {}
        for i in np.flatnonzero(lift):
            offset = wrist[i] @ normal + lift[i]
            ray = np.r_[(pins.get(i, pixels(wrist[i]))-center)/focal, 1.]
            tangent = ray*(offset/(normal@ray)) - (wrist[i]+lift[i]*normal)
            limit = .075 if i in paired_frames else cap
            targets[i] = wrist[i]+lift[i]*normal + tangent*min(1., limit/max(np.linalg.norm(tangent), 1.e-8))
        transition = set(targets)
        if ease_contacts:
            ease_paired_contacts(targets, wrist, paired, clearances, normal, fps)
        transition = sorted(targets.keys() - transition)
        if transition:
            eased_intervals.append((side, transition))
        for i, goal in targets.items():
            offset = goal @ normal
            origin = positions[i, shoulder]
            reach = (np.linalg.norm(positions[i, elbow]-origin)
                     + np.linalg.norm(wrist[i]-positions[i, elbow]) - .006)
            disk = origin + (offset-origin@normal)*normal
            radius_squared = reach*reach-np.sum((disk-origin)**2)
            if radius_squared <= 0.:
                if i in transition:
                    return refine(original, ease_contacts=False)
                raise ValueError('A clearance goal exceeds the arm reach.')
            radial = goal-disk
            target = disk + radial*min(1., np.sqrt(radius_squared)/max(np.linalg.norm(radial), 1.e-8))
            place_wrist(poses[i], params['translation'][i], native, world[i], chain, target)
            changed[i] = True

    if not changed.any():
        return None
    sys.path.insert(0, str(ENGINE))
    from reference_pose.native_surface import decoder, surface
    runtime = decoder(ENGINE, params, native)
    fitted, joints, motion = surface(runtime, poses[changed], params['translation'][changed])
    torso = torso_faces(np.asarray(read(original/'topology.json')), weights, names)
    baseline_intersections = forearm_inside_torso(world[changed], mesh[changed], torso, focal)
    intersections = forearm_inside_torso(motion, fitted, torso, focal)
    soles = np.union1d(support['sole_left'], support['sole_right'])
    floor_min = float((fitted @ normal-floor).min())
    if np.any(intersections & ~baseline_intersections) or floor_min < -.002:
        if eased_intervals:
            return refine(original, ease_contacts=False)
        raise ValueError('The exact skinned surface failed the floor or forearm clearance check.')
    for side, frames in eased_intervals:
        chain = list(ARM_CHAINS[side][1:])
        detected = xy[frames][:, [7+side, 9+side]]
        visible = confidence[frames][:, [7+side, 9+side]] > 3.35
        baseline = pixels(positions[frames][:, chain])
        solved_indices = np.searchsorted(np.flatnonzero(changed), frames)
        result = pixels(motion[solved_indices][:, chain][:, :, :3, 3])
        extra = np.linalg.norm(result-detected, axis=-1) - np.linalg.norm(baseline-detected, axis=-1)
        if np.any(visible & (extra > .025*size)):
            return refine(original, ease_contacts=False)
    if not np.array_equal(fitted[:, soles], mesh[changed][:, soles]):
        raise ValueError('A hand-only correction changed a sole.')
    original_peak = [angular_steps(world, chain).max(0).tolist() for chain in ARM_CHAINS]
    params['poses'] = poses
    world[changed] = motion
    mesh[changed] = fitted
    geometry['joints_camera'][changed] = joints
    report = dict(observed_wrist_intervals=observed_holds, corrected_frames=params['source_frames'][changed].tolist(),
                  paired_transition_frames={('left', 'right')[s]: params['source_frames'][indices].tolist()
                                            for s, indices in eased_intervals},
                  minimum_height_before_cm=float(100*heights.min()), minimum_height_after_cm=100*floor_min,
                  feet_bitwise_equal=True, maximum_arm_step_before_deg=original_peak,
                  maximum_arm_step_after_deg=[angular_steps(world, chain).max(0).tolist() for chain in ARM_CHAINS])
    if np.max(np.asarray(report['maximum_arm_step_after_deg']) - np.asarray(original_peak)) > 12.:
        if eased_intervals:
            return refine(original, ease_contacts=False)
        raise ValueError('The hand clearance correction introduces an abrupt arm rotation.')
    return params, geometry, transforms, report


def run(source, destination):
    original = source/'demo/body'
    fitted = refine(original)
    if fitted is None:
        raise ValueError('No hand clearance correction is required.')
    params, geometry, transforms, report = fitted
    body = destination/'demo/body'
    (body/'solved').mkdir(parents=True)
    for name in ('manifest.json', 'native_cache.npz', 'automatic_support_report.json', 'support.npz', 'topology.json'):
        shutil.copy2(original/name, body/name)
    shutil.copy2(source/'config.json', destination/'config.json')
    np.savez_compressed(body/'solved/geometry.npz', **geometry)
    np.savez_compressed(body/'solved/transforms.npz', **transforms)
    np.savez_compressed(body/'final_parameters.npz', **params)
    env = dict(os.environ, MHA_JOB_DIR=str(destination), MHA_REFERENCE_CLIP='body')
    subprocess.run([sys.executable, str(ROOT/'pipeline/pack_result.py')], env=env, check=True)
    path = destination/'result/result.json'
    result = read(path)
    result['camera'] = read(source/'result/result.json')['camera']
    result['limitations'] = 'Rotating camera and approximate common floor. Hand contact tested on SOMA.'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    (destination/'palm_clearance_trial.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.destination.resolve())
