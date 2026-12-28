"""Fit a transition onto the back while preserving supported upright poses."""

import json
import sys

import numpy as np
import torch

from mha_reference.paths import ENGINE
from .body_support_fit import points_by_bone, rotation


class RejectedRestingPose(Exception):
    """The candidate does not satisfy the geometric checks."""


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def blend(when, samples):
    knots, weights = np.asarray(samples, dtype=float).T
    return np.interp(when, knots, weights, left=0., right=weights[-1])


def fit(body, evidence, alternate, constraints):
    source = archive(body/'final_parameters.npz')
    native = archive(body/'native_cache.npz')
    support = archive(body/'support.npz')
    before = archive(body/'solved/geometry.npz')
    matrices = archive(body/'solved/transforms.npz')['transforms']
    observations = read(body/'observations.json')
    manifest = read(body/'manifest.json')
    frames = source['source_frames']
    if not (np.array_equal(frames, before['source_frames'])
            and (alternate is None or np.array_equal(frames, alternate['source_frames']))
            and frames.tolist() == [r['frame'] for r in observations]):
        raise ValueError('The motion and reference must share an identical source grid.')
    window = frames >= constraints['start']
    if window.sum() < 8:
        raise ValueError('There are too few frames in the settle interval.')
    times = frames[window]
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    baseline = matrices[window]
    vertices = before['vertices_camera'][window]
    positions = baseline[..., :3,3]
    trunk = positions[:, [13,41]].mean(1) - positions[:, [68,73]].mean(1)
    trunk /= np.linalg.norm(trunk, axis=1, keepdims=True).clip(min=1.e-8)
    old_contacts = (support['state'][window] > 0).any(1)
    supported_back = (blend(times, constraints['back_support']) >= .9) & (abs(trunk @ normal) < .42)
    if (old_contacts & ~supported_back).any():
        raise RejectedRestingPose('The interval overlaps foot contacts without a corroborated low torso.')
    names, skin_names = (read(body/path) for path in ('joint_names.json', 'skin_joint_names.json'))
    weights = archive(body/'skinning.npz')['weights']
    heights = vertices @ normal - floor

    regions = {
        'skull': ('Head',), 'chest': ('Spine2', 'Chest'), 'pelvis': ('Hips',),
        'left_heel': ('LeftFoot',), 'right_heel': ('RightFoot',),
    }
    near = constraints.get('near_hand', 'right')
    regions[near + '_palm'] = (near.capitalize() + 'Hand',)
    far_shoulder, far_elbow, far_wrist = (13,14,15) if near == 'right' else (41,42,43)
    pinned = {part for region in constraints['supports'] for part in regions[region]}
    # The upper arms can roll onto another side of the skin during the fit.
    pinned.update(('LeftArm', 'RightArm'))
    local, bone_ids = points_by_bone(vertices, heights, weights, skin_names, names, baseline, pinned)
    support_columns = {part: np.flatnonzero(np.isin(bone_ids, [names.index(k) for k in group]))
                       for part, group in regions.items()}
    for part in constraints['supports']:
        if len(support_columns[part]) == 0:
            raise ValueError(f'No native skin patch was found for {part}.')

    xy = np.asarray([row['xy'] for row in observations])[window]
    score = np.asarray([row['scores'] for row in observations])[window]
    rt_ids = [5,6,7,8,9,10,11,12,13,14,15,16,17,20]
    joint_ids = [13,41,14,42,15,43,68,73,69,74,70,75,72,77]
    target = xy[:, rt_ids]
    confidence = np.clip((score[:, rt_ids] - 2.9) / 2.8, 0., 1.)
    if alternate is not None:
        sp_ids = [5,6,7,8,62,41,9,10,11,12,13,14,15,18]
        sapiens = alternate['xyc'][window][:, sp_ids]
        difference = np.linalg.norm(sapiens[..., :2] - target, axis=-1)
        b = np.clip((sapiens[..., 2] - .42) / .40, 0., 1.)
        agreement = np.clip((31. - difference) / 21., .2, 1.)
        consensus = np.maximum(confidence+b, 1.e-8)
        target = (confidence[..., None]*target + b[..., None]*sapiens[..., :2]) / consensus[..., None]
        confidence = np.maximum(confidence,b) * np.where(np.minimum(confidence,b) > .30, agreement, .80)
    confidence[:, [4,5,10,11,12,13]] *= 1.55

    skull_samples = evidence.get('skull_centers', [])
    skull_grid = np.zeros((len(times),2))
    skull_valid = np.zeros(len(times),bool)
    for frame, x, y in skull_samples:
        index = np.searchsorted(times, frame)
        if index < len(times) and times[index] == frame:
            skull_grid[index] = (x,y)
            skull_valid[index] = True
    skull_vertices = weights[:, skin_names.index('Head')] > .8
    local_skull = (vertices[0, skull_vertices] - positions[0,7]) @ baseline[0,7,:3,:3]
    skull_center = np.percentile(local_skull, [7,93], axis=0).mean(0)

    torch.set_num_threads(4)
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float64)
    local, normal_t = tensor(local), tensor(normal)
    selected = [1,2,3,4,5,6,7,12,13,14,15,40,41,42,43,68,69,70,71,73,74,75,76]
    lookup = {joint:i for i,joint in enumerate(selected)}
    required = set(bone_ids.tolist() + joint_ids + selected)
    parents = native['parents']
    for joint in tuple(required):
        while joint:
            joint = int(parents[joint])
            required.add(joint)
    joints = sorted(required)
    indices = {joint:i for i,joint in enumerate(joints)}
    patches = [indices[joint] for joint in bone_ids]

    trans = tensor(source['translation'][window])
    q = tensor(source['poses'][window])
    offsets, pre, post = (tensor(native[key]) for key in ('offsets', 'orient_parent_t', 'orient'))
    phase = tensor(blend(times, constraints['influence']))
    supine = tensor(blend(times, constraints['back_support']))
    view_up = tensor(blend(times, constraints['upward_gaze']))
    redirection = tensor(blend(times, constraints['resting_limbs']))
    toe_weights = [tensor(blend(times, samples)) for samples in constraints.get('toe_lift', [])]
    if not toe_weights:
        toe_weights = [redirection, redirection]
    far_hand_weight = redirection * constraints.get('lower_far_hand', True)
    target_height = .006 - redirection*.003
    support_tolerance = .017 - redirection*.008
    reference, weight = tensor(target), tensor(confidence)
    mask_center, head_weight = tensor(skull_grid), tensor(skull_valid)
    observed_heel = tensor(xy[:, [19, 22]])
    heel_confidence = tensor(np.clip((score[:, [19,22]]-3.5)/2.4, 0., 1.))
    nose_target = tensor(xy[:,0])
    nose_confidence = tensor(np.clip((score[:,0]-4.3)/1.2, 0., 1.))
    nose, skull = tensor(native['face_local'][0]), tensor(skull_center)
    known_states = {part: tensor(blend(times,schedule))*phase for part,schedule in constraints['supports'].items()}
    dominant_names = np.asarray(skin_names)[weights.argmax(axis=1)]
    focal = float(manifest['focal_px'])
    center_t = tensor(np.asarray(manifest['image_size']) / 2)
    support_order = ('left_heel','right_heel')
    angles = torch.zeros((len(times),len(selected),3),dtype=q.dtype,requires_grad=True)
    delta_root = torch.zeros_like(trans, requires_grad=True)
    old_direction = (positions[:, [13,41]].mean(1) - positions[:, [68,73]].mean(1))
    limits = tensor([.65,.40,.44,.58,.46,.60,.90,.33,.80,1.05,.90,.33,.80,1.05,.90,
                     .68,.78,.86,.60,.68,.78,.86,.60])

    def projection(points):
        return points[..., :2] * focal / points[..., 2:].clamp_min(.12) + center_t

    def evaluate():
        updates = angles.tanh() * phase[:,None,None] * limits[None,:,None]
        move = delta_root.tanh() * phase[:,None] * tensor([.20,.20,.45])
        turns = rotation(updates)
        r = {0:torch.eye(3,dtype=q.dtype).expand(len(q),3,3)}
        p = {0:torch.zeros_like(trans)}
        for joint in joints[1:]:
            parent = int(parents[joint])
            update = q[:,joint-1] @ turns[:,lookup[joint]] if joint in lookup else q[:,joint-1]
            r[joint] = r[parent] @ pre[joint] @ update @ post[joint]
            p[joint] = trans + move if joint == 1 else p[parent] + r[parent] @ offsets[joint]
        rot = torch.stack([r[joint] for joint in joints], dim=1)
        pos = torch.stack([p[joint] for joint in joints], dim=1)
        sample = torch.einsum('npij,npj->npi',rot[:,patches],local) + pos[:,patches]
        height = sample @ normal_t - floor
        joint_image = projection(torch.stack([p[j] for j in joint_ids], dim=1))
        image_error = (joint_image-reference) / 7.
        image_loss = (weight[...,None]*torch.nn.functional.smooth_l1_loss(image_error,torch.zeros_like(image_error),reduction='none')).mean()
        loss = 2.3 * image_loss + (phase * (torch.relu(.001-height).amax(1)/.012).square()).mean()*2.5
        for part, state in known_states.items():
            cols = support_columns[part]
            support_height = height[:,cols].amin(1)
            loss = loss + .65*(state*((support_height-target_height)/support_tolerance).square()).mean()
            if part in support_order:
                side = support_order.index(part)
                near = torch.softmax(-height[:,cols]/.009, dim=1)
                pixel = projection((sample[:,cols]*near[...,None]).sum(1))
                loss = loss + .22*(state*heel_confidence[:,side]*((pixel-observed_heel[:,side])/9.).square().mean(1)).mean()
        trunk_up = (p[13]+p[41]-p[68]-p[73])*.5
        lateral = p[13]-p[41]
        chest_front = torch.nn.functional.normalize(torch.linalg.cross(lateral,trunk_up),dim=1)
        loss = loss + .65*(supine*(1.-chest_front@normal_t).square()).mean()
        head_center = p[7] + r[7] @ skull
        loss = loss + .65*(head_weight*((projection(head_center)-mask_center)/10.).square().mean(1)).mean()
        head_front = torch.nn.functional.normalize(r[7] @ (nose-skull), dim=1)
        # Leave some lateral tilt at rest. The main constraint concerns pitch.
        loss = loss + .75*(view_up*(torch.relu(.84-head_front@normal_t)).square()).mean()
        nose_error = (projection(p[7] + r[7] @ nose) - nose_target) / 8.
        loss = loss + .38*(redirection*nose_confidence*nose_error.square().mean(1)).mean()
        for (ankle, tip), toe_weight in zip(((70,72), (75,77)), toe_weights):
            foot_axis = torch.nn.functional.normalize(p[tip]-p[ankle], dim=1)
            loss = loss + .38*(toe_weight*torch.relu(.68-foot_axis@normal_t).square()).mean()
        # On the back, the half-visible arm rests on the far side of the chest.
        loss = loss + .70*(far_hand_weight*((p[far_wrist]@normal_t-floor-.055)/.075).square()).mean()
        loss = loss + .25*(far_hand_weight*((p[far_elbow]@normal_t-floor-.075)/.085).square()).mean()
        loss = loss + .22*(far_hand_weight*torch.relu((p[far_shoulder][:,2]+.10-p[far_wrist][:,2])/.10).square()).mean()
        loss = loss + .16*(updates/.26).square().mean() + .14*(move/.080).square().mean()
        loss = loss + .48*(updates.diff(n=2,dim=0)/.070).square().mean() + .62*(move.diff(n=2,dim=0)/.021).square().mean()
        loss = loss + .12*((trunk_up-tensor(old_direction))/.11).square().mean()
        return loss, turns, move

    optimizer = torch.optim.LBFGS([angles,delta_root], lr=.75, max_iter=360, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = evaluate()[0]
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        loss, turns, move = evaluate()
        for joint,index in lookup.items():
            source['poses'][window,joint-1] = (q[:,joint-1] @ turns[:,index]).numpy()
        source['translation'][window] = (trans+move).numpy()
    vertex_regions = {part: np.isin(dominant_names, group) for part,group in regions.items()}
    report = dict(loss=float(loss), source_interval=times[[0,-1]].tolist(),
                  replaced_floor_foot_frames=times[old_contacts].tolist())
    return source, report, window, vertex_regions


def settle(body, evidence, alternate, constraints):
    candidate, report, window, regions = fit(body, evidence, alternate, constraints)
    sys.path.insert(0, str(ENGINE))
    from reference_pose.native_surface import decoder, surface
    geom = archive(body/'solved/geometry.npz')
    transforms = archive(body/'solved/transforms.npz')
    support = archive(body/'support.npz')
    normal, floor = support['ground_normal'], float(support['ground_offset'])
    runtime = decoder(ENGINE, candidate, archive(body/'native_cache.npz'))
    vertices, joints, world = surface(runtime, candidate['poses'][window], candidate['translation'][window])
    correction = np.maximum(.0015 - (vertices@normal-floor).min(1), 0.)
    distances = abs(np.arange(len(correction))[:,None]-np.arange(len(correction))[None,:])
    correction = np.max(correction[None,:] * np.clip(1. - distances/3., 0., 1.)**2, axis=1)
    if correction.max() > .024:
        raise RejectedRestingPose(f'The native skin requires more than 24 mm of correction: {correction.max()*1000:.1f} mm.')
    if correction.any():
        candidate['translation'][window] += correction[:,None] * normal
        vertices,joints,world = surface(runtime,candidate['poses'][window],candidate['translation'][window])
    exact_height = vertices @ normal - floor
    if exact_height.min() < -.0005:
        raise RejectedRestingPose('A surface crosses the estimated floor after decoding.')

    samples = [frame for frame in constraints['review_frames'] if frame in candidate['source_frames'][window]]
    indices = np.searchsorted(candidate['source_frames'][window], samples)
    previous_height = geom['vertices_camera'][window] @ normal - floor
    for tag, values in (('before',previous_height), ('after',exact_height)):
        report[tag] = {part: np.round(values[:, ids].min(1)[indices]*100,2).tolist() for part,ids in regions.items()}
    report.update(review_frames=samples, exact_correction_mm=float(correction.max()*1000),
                  exact_minimum_height_mm=float(exact_height.min()*1000))
    geom['vertices_camera'][window],geom['joints_camera'][window] = vertices,joints
    transforms['transforms'][window] = world
    replaced = np.isin(candidate['source_frames'], report['replaced_floor_foot_frames'])
    support['state'][replaced] = 0
    support['contact'][replaced] = 0
    return candidate, geom, transforms, support, report
