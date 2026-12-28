"""Recover leg shape and body travel when the actor steps across the supporting foot."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares


def runs(values):
    cuts = np.flatnonzero(np.diff(np.r_[-1, values, -1]))
    return [(a, b, values[a]) for a, b in zip(cuts[:-1], cuts[1:])]


def exchanges(state, xy, scores, fps, joints=None, ground_normal=None):
    support = (state > 0) @ np.array([1, 2])
    hips = xy[:, :2].mean(1)
    steps = []
    for a, b, code in runs(support):
        if code not in (1, 2) or b - a < .2 * fps:
            continue
        side = code - 1
        relative = hips[a:b] - xy[a:b, 4 + side]
        confident = scores[a:b, [0, 1, 4 + side]].min(1) > .35
        if confident.sum() < 3:
            continue
        horizontal = relative[confident, 0]
        crossing = horizontal.min() < 0 < horizontal.max()
        if joints is not None:
            hips3 = joints[a:b, :2].mean(1)
            foot = joints[a:b, 4+side]
            r = (hips3-foot)[confident]
            n = unit(ground_normal)
            ground = r - np.outer(r@n, n)
            length = np.median(norm(joints[a:b, side]-joints[a:b, 2+side]) +
                               norm(joints[a:b, 2+side]-foot))
            stride = ground[-2:].mean(0)-ground[:2].mean(0)
            along = ground@unit(stride)
            # A camera looking down the line of travel can see almost no
            # horizontal crossing. Measure the passage in the ground plane.
            through = (norm(stride).item() > .15*length and
                       along.min() < -.035*length and along.max() > .035*length)
            visible_travel = norm(relative[confident][-2:].mean(0)-relative[confident][:2].mean(0)).item()
            projected_leg = np.median(norm(xy[a:b, side]-xy[a:b, 2+side])+
                                      norm(xy[a:b, 2+side]-xy[a:b, 4+side]))
            crossing |= through and visible_travel > .04*projected_leg
        if crossing:
            steps.append((a, b, side))
    windows = []
    for first, second in zip(steps, steps[1:]):
        a, end, left = first
        start, b, right = second
        if left == right or start - end > .4 * fps or (support[end:start] == 0).any():
            continue
        pad = round(.22 * fps)
        a, b = max(0, a-pad), min(len(support), b+pad)
        if windows and a <= windows[-1][1]:
            windows[-1][1] = b
        else:
            windows.append([a, b])
    return windows


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def unit(x):
    return x / np.maximum(norm(x), 1.e-12)


def reconstruct(hip, knee, foot, shift, offset, swivel):
    h = hip + shift[:, None]
    target = foot + offset
    old = unit(foot - hip)
    axis = unit(target - h)
    thigh = knee - hip
    upper = norm(thigh)
    lower = norm(foot - knee)
    pole = unit(thigh - old * (old * thigh).sum(-1, keepdims=True))
    turn = np.cross(old, axis)
    moved = np.cross(turn, pole)
    pole += moved + np.cross(turn, moved) / np.maximum(1 + (old*axis).sum(-1, keepdims=True), 1.e-8)
    pole = np.cos(swivel[..., None])*pole + np.sin(swivel[..., None])*np.cross(axis, pole)
    distance = norm(target-h)
    along = (upper**2-lower**2+distance**2)/(2*np.maximum(distance, 1.e-8))
    k = h + axis*along + pole*np.sqrt(np.maximum(0, upper**2-along**2))
    return h, k, target, distance - upper - lower


def solve(world, observation, score, state, clearance, normal, focal, center, fps, motion=None):
    project = lambda p: p[..., :2] * focal / p[..., 2:] + center
    hip, knee, foot, shoulder = np.split(world, 4, axis=1)
    n = len(world)
    blend = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / max(2., .16*fps))
    blend = blend**2 * (3 - 2*blend)
    free = np.zeros(state.shape)
    for side in range(2):
        for a, b, flag in runs((state[:, side] == 0).astype(int)):
            if flag:
                radius = np.minimum(np.arange(1, b-a+1), np.arange(b-a, 0, -1))
                free[a:b, side] = np.minimum(radius/(.16*fps), 1)
    proj = project(world)
    valid = np.isfinite(observation).all(-1)
    confidence = np.sqrt(np.where(valid, np.nan_to_num(score, nan=0.), 0))
    observation = np.where(valid[..., None], observation, proj)
    # The comparison is relative to the bearing ankle. A constant detector
    # offset at the sole should not translate the whole shot in the image.
    bearing = state > 0
    weights = bearing*confidence[:, 4:6]**2
    weights /= np.maximum(weights.sum(1, keepdims=True), 1.e-6)
    support_bias = ((observation[:, 4:6] - proj[:, 4:6])*weights[..., None]).sum(1)
    relative_error = observation - support_bias[:, None] - proj
    absolute_error = observation - proj
    # A bearing ankle can be misidentified even at high confidence. Only
    # attribute their shared displacement to the joint under consideration.
    shared = np.where(absolute_error*relative_error > 0,
                      np.sign(absolute_error)*np.minimum(abs(absolute_error), abs(relative_error)), 0)
    target = proj + shared
    active = confidence * np.array([1, 1, .95, .95, .65, .65, .45, .45])
    identity = sparse.eye(n, format='csr')
    d1 = identity[1:]-identity[:-1]
    d2 = d1[1:]-d1[:-1]
    scales = np.array([.07, .07, .05, .30, .30] + [.05, .05, .045]*2)

    def unpack(x):
        coeff = x.reshape(n, 11)*blend[:, None]
        shift = coeff[:, :3]
        swivel = coeff[:, 3:5]
        offset = coeff[:, 5:].reshape(n, 2, 3)*free[..., None]
        # A rigid ankle offset carries every sole point by the same distance.
        depth = offset@normal
        offset += np.maximum(0, -clearance-depth)[..., None]*normal
        return shift, swivel, offset

    tracks = []
    if motion is not None:
        step, reliability = motion
        for lag in sorted(set([1, max(2, round(.1*fps))])):
            velocity = np.stack([step[i:i+n-lag] for i in range(lag)]).sum(0)
            weight = np.stack([reliability[i:i+n-lag] for i in range(lag)]).min(0)
            tracks.append((lag, velocity, np.sqrt(weight)[..., None]/(2.2*np.sqrt(lag))))
    lag = max(1, round(.10*fps))
    travel = observation[lag:] - observation[:-lag]
    reliable = np.minimum(confidence[lag:], confidence[:-lag])
    stops = travel[lag:] - travel[:-lag]
    stop_weight = np.minimum(reliable[lag:], reliable[:-lag])

    def residual(x):
        shift, swivel, offset = unpack(x)
        h, k, a, reach = reconstruct(hip, knee, foot, shift, offset, swivel)
        image = project(np.concatenate((h, k, a, shoulder+shift[:, None]), axis=1))
        err = (image - target)*active[..., None]/5
        # Pseudo-Huber only for observed pixels. Keep the bone constraints stiff.
        robust = err / np.sqrt((np.sqrt(1+(err/1.6)**2)+1)/2)
        movement = np.column_stack((shift, swivel, offset.reshape(n, 6))) / scales
        primary = np.column_stack((robust.reshape(n, 16), np.maximum(reach[..., 0]+.0001, 0)/.0003,
                                   x.reshape(n, 11)/scales))
        terms = [primary.ravel(), (np.diff(movement, axis=0)*3*fps/30).ravel(),
                 (np.diff(movement, n=2, axis=0)*6*(fps/30)**2).ravel()]
        for lag, velocity, weight in tracks:
            delta = (image[lag:] - image[:-lag] - velocity)*weight
            terms.append((delta/np.sqrt((np.sqrt(1+(delta/2)**2)+1)/2)).ravel())
        stride = max(1, round(.10*fps))
        predicted = image[stride:] - image[:-stride]
        for err, weight in ((predicted-travel, reliable), (predicted[stride:]-predicted[:-stride]-stops, stop_weight)):
            delta = err*weight[..., None]/4
            terms.append((delta/np.sqrt((np.sqrt(1+(delta/1.6)**2)+1)/2)).ravel())
        return np.concatenate(terms)

    blocks = [sparse.kron(identity, np.ones((29, 11))), sparse.kron(abs(d1), np.ones((11, 11))),
              sparse.kron(abs(d2), np.ones((11, 11)))]
    for lag, _, __ in tracks:
        blocks.append(sparse.kron(identity[lag:]+identity[:-lag], np.ones((16, 11))))
    stride = max(1, round(.10*fps))
    blocks.append(sparse.kron(identity[stride:]+identity[:-stride], np.ones((16,11))))
    blocks.append(sparse.kron(identity[2*stride:]+identity[stride:-stride]+identity[:-2*stride], np.ones((16,11))))
    # Estimate one pelvic offset per stance, with additional knots inside
    # a long hold. Fast motion within that stance still comes from the base
    # capture. Individual knee observations cannot pull the pelvis each frame.
    knots = [0, n-1]
    support = (state > 0) @ np.array([1, 2])
    for a, b, _ in runs(support):
        if b-a >= .17*fps:
            pieces = max(1, int(np.ceil((b-a)/(.55*fps))))
            knots.extend(a+(np.arange(pieces)+.5)*(b-a-1)/pieces)
    knots = np.unique(knots)
    t = np.arange(n)
    j = np.clip(knots.searchsorted(t, side='right')-1, 0, len(knots)-2)
    u = (t-knots[j])/(knots[j+1]-knots[j])
    weight = u**2*(3-2*u)
    basis = sparse.csr_matrix((np.r_[1-weight, weight], (np.tile(t, 2), np.r_[j, j+1])),
                              shape=(n, len(knots)))
    positions = sparse.kron(basis, np.vstack((np.eye(3), np.zeros((8, 3)))))
    joints = sparse.kron(identity, np.vstack((np.zeros((3, 8)), np.eye(8))))
    mapping = sparse.hstack((positions, joints), format='csr')
    pattern = sparse.vstack(blocks, format='csr') @ mapping
    inputs = np.r_[np.tile(scales[:3], len(knots)), np.tile(scales[3:], n)]
    fit = least_squares(lambda x: residual(mapping @ x), np.zeros(len(inputs)), jac_sparsity=pattern,
                        max_nfev=50, ftol=1.e-4, xtol=1.e-5, x_scale=inputs)
    shift, swivel, offset = unpack(mapping @ fit.x)
    limit = np.maximum(norm(foot-hip), norm(knee-hip)+norm(foot-knee)-.00006)
    for _ in range(32):
        for side in range(2):
            ray = hip[:, side]+shift-foot[:, side]-offset[:, side]
            shift -= unit(ray)*np.maximum(0, norm(ray)-limit[:, side])
    return shift, swivel, offset


def run(body, output, flow=None, audit=None, world_override=None):
    with (body/'manifest.json').open(encoding='utf8') as stream:
        meta = json.load(stream)
    rows = json.loads((body/'observations.json').read_text(encoding='utf8'))
    ids = [11, 12, 13, 14, 15, 16, 5, 6]
    xy = np.array([row['xy'] for row in rows])[:, ids]
    confidence = np.clip((np.array([row['scores'] for row in rows])[:, ids]-1.5)/3, 0, 1)
    support = np.load(body/'support.npz')
    state, normal = support['state'], support['ground_normal']
    if world_override is None:
        with np.load(body/'solved/transforms.npz') as geometry:
            world_override=geometry['transforms']
    world = world_override[..., :3, 3][:, [68,73,69,74,70,75,13,41]].astype(float)
    fps=meta['fps']
    windows = exchanges(state, xy, confidence, fps, world[:, :6], normal)
    times=np.arange(len(state), dtype=float)
    if flow:
        tracks = np.load(flow)
        indices = [tracks['ids'].tolist().index(i) for i in ids]
        origin = tracks['xy'][:, indices]
        forward = tracks['forward'][:, indices] - origin[:-1]
        backward = origin[1:] - tracks['backward'][:, indices]
        weight = tracks['quality'][:, indices]*np.exp(-norm(forward-backward)[..., 0]**2/16)
        # Down-weight image patches that were seeded on a different feature.
        if origin.shape != xy.shape:
            raise ValueError('Image tracks must come from the same source frames')
        weight *= np.exp(-norm(origin[:-1]-xy[:-1])[..., 0]**2/100)
        motion = np.nan_to_num((forward+backward)*.5, posinf=0., neginf=0.)
        weight = np.nan_to_num(weight, posinf=0., neginf=0.)
    if audit:
        data=json.loads(audit.read_text(encoding='utf8'))
        record=data['record']
        rows=data['samples']
        camera=json.loads((Path(record['folder'])/'result.json').read_text(encoding='utf8'))['camera']
        inv=np.linalg.inv(np.array(record['preview_matrix']).reshape(4,4))
        axes=np.asarray(camera['rotation'])@np.diag([1,-1,-1])
        basis=inv[:3,:3]@axes/100
        origin=(inv[3,:3]-camera['position'])@axes/100
        roles=[role+side for role in ('thigh','calf','foot','upperarm') for side in ('.l','.r')]
        world=np.array([[row[key]['position'] for key in roles] for row in rows])@basis+origin
        normal=unit(basis[1])
        clearance=np.array([[row['sole_clearance_cm'][key] for key in ('leg.l','leg.r')] for row in rows])*norm(basis[1])
        fps=data['fps']
        times=np.arange(len(rows))*meta['fps']/fps
        def sample(values):
            return np.stack([np.interp(times, np.arange(len(values)), v)
                             for v in values.reshape(len(values), -1).T],axis=1).reshape((len(times),)+values.shape[1:])
        windows=np.searchsorted(times,np.asarray(windows,dtype=int)).tolist()
        xy=sample(xy);confidence=sample(confidence)
        state=np.maximum(state[np.minimum(np.floor(times).astype(int),len(state)-1)],
                         state[np.minimum(np.ceil(times).astype(int),len(state)-1)])
        for event in record['contacts']['intervals']:
            if event['limb'] in ('leg.l','leg.r'):
                held=(np.arange(len(rows))+record['start']>=event['start'])&(np.arange(len(rows))+record['start']<=event['end'])
                state[held,int(event['limb']=='leg.r')]=3
        if flow:
            motion=np.diff(sample(np.r_[np.zeros_like(motion[:1]),motion.cumsum(0)]),axis=0)
            weight=np.asarray([weight[int(a):max(int(a)+1,int(np.ceil(b)))].min(0) for a,b in zip(times,times[1:])])
    else:
        vertices = np.load(body/'solved/geometry.npz')['vertices_camera']
        clearance = np.stack([(vertices[:, support[k]]@normal).min(1) - support['ground_offset']
                              for k in ('sole_left','sole_right')], axis=1)
    clearance = np.maximum(0, clearance-.003)
    shift = np.zeros((len(state), 3))
    swivel = np.zeros((len(state), 2))
    offset = np.zeros((len(state), 2, 3))
    for start, end in windows:
        s = slice(start, end)
        observed_motion = (motion[start:end-1], weight[start:end-1]) if flow else None
        shift[s], swivel[s], offset[s] = solve(world[s], xy[s], confidence[s], state[s], clearance[s], normal,
                                               meta['focal_px'], np.array(meta['image_size'])/2, fps,
                                               observed_motion)
    h, k, a, reach = reconstruct(*np.split(world[:, :6], 3, axis=1), shift, offset, swivel)
    inactive = (shift == 0).all(1) & (swivel == 0).all(1) & (offset == 0).all((1, 2))
    k[inactive] = world[inactive, 2:4]
    lengths = np.max(abs(norm(k-h)-norm(world[:, 2:4]-world[:, :2])))
    if np.max(abs(offset[state>0]), initial=0) > 1.e-8 or lengths > .00008 or reach.max() > .00008:
        raise ValueError('Violation of rigid reach or foot support')
    np.savez_compressed(output, time=times, shift=shift, swivel=swivel, ankle_offset=offset, knee=k, ankle=a,
                        rotvec=np.zeros_like(shift), windows=np.asarray(windows))
    print('Support exchanges:', windows, 'Maximum pelvis correction (cm):', round(norm(shift).max()*100, 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('body', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--flow', type=Path)
    parser.add_argument('--audit', type=Path, help='Reconstruct an evaluated target using its actual joint positions.')
    args = parser.parse_args()
    run(args.body, args.output, args.flow, args.audit)
