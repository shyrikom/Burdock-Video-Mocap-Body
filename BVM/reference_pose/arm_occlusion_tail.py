"""Keep a lost arm coherent when a shot ends before it is visible again."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial.transform import Rotation, Slerp

from .arm_phase import solve_wrist
from .arm_reappearance import angular_steps
from .arm_visibility import ARM_CHAINS, forearm_inside_torso
from .grip import set_world, world_fk
from .hidden_arm import relative_rotations


def terminal_candidates(world, points, scores, focal, center, torso, fps):
    coords = world[..., :3, 3]
    pixels = coords[..., :2]*focal/np.maximum(coords[..., 2:], .001)+center
    torso = np.maximum(torso, 25.)
    settle_window = max(5, round(.65*fps))
    minimum_gap = round(.48*fps)
    if len(world) < 2*settle_window:
        return []
    events = []
    for side, chain in enumerate(ARM_CHAINS):
        other_wrist = ARM_CHAINS[1-side][-1]
        steady = np.linalg.norm(np.diff(pixels[:, [0, 4, other_wrist]], axis=0), axis=-1).max(1)/torso[1:]
        confidence = scores[:, 9+side]
        disagreement = np.linalg.norm(points[:, 9+side]-pixels[:, chain[-1]], axis=1)/torso
        if (np.quantile(steady[-settle_window:], .9) > .032
                or (confidence[-settle_window:] >= 3.65).mean() > .12
                or (scores[-settle_window:, 10-side] > 4.).mean() < .8):
            continue
        impulses = np.flatnonzero((disagreement > .42) & (confidence < 2.5))
        horizon = max(round(.25*fps), len(world)-round(2.35*fps))
        impulses = impulses[(impulses >= horizon) & (impulses < len(world)-minimum_gap)]
        if not len(impulses):
            continue
        impulse = int(impulses[-1])
        stable = max(4, round(.23*fps))
        settled = next((i for i in range(impulse, len(steady)-stable) if (steady[i:i+stable] < .032).all()), None)
        if settled is None:
            continue
        rest = settled+stable
        first = max(1, impulse-round(.36*fps))
        events.append(dict(side=side, start=first, impulse=impulse, settle=rest, stop=len(world)))
    return events


def fit(event, params, native, world, mesh, faces, camera, points, scores, torso, fps, masks, landmarks):
    side = event['side']
    chain = list(ARM_CHAINS[side])
    focal, center = camera

    def project(positions):
        return positions[..., :2]*focal/positions[..., 2:]+center

    start, impulse, settle = (event[name] for name in ('start', 'impulse', 'settle'))
    stop = len(world)
    wrist = 9+side
    alternate = landmarks[:, 15+side]
    disagreement = np.linalg.norm(alternate[:, :2]-points[:, wrist], axis=1)
    residual = np.linalg.norm(points[:, wrist]-project(world[:, chain[-1], :3, 3]), axis=1)
    supported = ((landmarks[:, 13+side, 2] >= .65) & (disagreement < .14*torso)
                 & (scores[:, wrist] > 3.65) & (residual < .09*torso))
    anchors = np.flatnonzero(supported[start:impulse])+start
    if not len(anchors) or supported[impulse:].mean() > .08:
        return None
    anchor = int(anchors[-1])
    active = np.arange(anchor+1, stop)
    if sum(int(i) in masks for i in active) < .77*len(active):
        return None
    relative = relative_rotations(world, chain)
    quiet = slice(max(anchor+1, settle-1), min(stop, settle+round(.55*fps)))
    rotation_path = []
    for j in range(3):
        rest = Rotation.from_matrix(relative[quiet, j]).mean().as_matrix()
        rotation_path.append(Slerp([0., 1.], Rotation.from_matrix([relative[anchor, j], rest])))
    amount = np.clip((active-anchor)/(settle-anchor), 0., 1.)
    amount = amount**2*(3.-2.*amount)
    rotations = [path(amount).as_matrix() for path in rotation_path]
    poses = params['poses'][active].copy()
    translation = params['translation'][active]
    trajectory = []
    for k, i in enumerate(active):
        heading = world[i, 4, :3, :3]
        for joint, angles in zip(chain, rotations):
            heading = heading@angles[k]
            set_world(poses[k], world_fk(poses[k], translation[k], native), joint, heading, native)
        trajectory.append(world_fk(poses[k], translation[k], native))
    trajectory = np.asarray(trajectory)
    pixels = project(trajectory[:, chain[-1], :3, 3])
    shifts = np.zeros_like(pixels)
    fields = {}
    margin = max(2., .06*np.median(torso[active]))
    for k, i in enumerate(active):
        mask = masks.get(i)
        if mask is None:
            continue
        interior = distance_transform_edt(mask[..., 0] > 0) > margin
        if not interior.any():
            continue
        field, nearest = distance_transform_edt(~interior, return_indices=True)
        fields[k] = field
        x, y = np.rint(pixels[k]).astype(int)
        if 0 <= y < field.shape[0] and 0 <= x < field.shape[1] and field[y, x] > .1:
            shifts[k] = nearest[:, y, x][::-1]-pixels[k]
    smooth = gaussian_filter1d(shifts, max(.7, fps/30), axis=0, mode='constant')
    for k in np.flatnonzero(np.linalg.norm(smooth, axis=1) > .3):
        offset = .85*shifts[k]+.30*smooth[k] if np.linalg.norm(shifts[k]) else smooth[k]
        trial = solve_wrist(poses[k], translation[k], native, trajectory[k], chain, pixels[k]+offset, camera)
        if trial is not None:
            poses[k], trajectory[k] = trial
        if k not in fields:
            continue
        # Swivel the elbow on the two-bone circle with the wrist held fixed.
        current = trajectory[k]
        root, elbow, hand = current[chain, :3, 3]
        axis = hand-root
        axis /= max(np.linalg.norm(axis), 1e-6)
        angles = np.radians(np.arange(-62, 63, 2))
        swivels = Rotation.from_rotvec(axis*angles[:, None]).as_matrix()
        probes = project(root+swivels@(elbow-root))
        distance = map_coordinates(fields[k], probes[:, ::-1].T, order=1, mode='nearest')
        swivel = swivels[np.argmin(distance**2+18.*angles**2)]
        for joint in chain[:2]:
            set_world(poses[k], world_fk(poses[k], translation[k], native), joint, swivel@current[joint, :3, :3], native)
        set_world(poses[k], world_fk(poses[k], translation[k], native), chain[-1], current[chain[-1], :3, :3], native)
        trajectory[k] = world_fk(poses[k], translation[k], native)

    for k, field in fields.items():
        arm = project(trajectory[k, chain[1:], :3, 3])
        if np.any(map_coordinates(field, arm[:, ::-1].T, order=1, mode='constant', cval=np.inf) > margin+1.):
            return None
    before = forearm_inside_torso(world[active], mesh[active], faces, focal)
    after = forearm_inside_torso(trajectory, mesh[active], faces, focal)
    if np.any(after & ~before):
        return None
    old = world[anchor:stop]
    new = np.concatenate([old[:1], trajectory])
    velocities = [angular_steps(values, chain).max() for values in (old, new)]
    impulses = [np.linalg.norm(np.diff(project(values[:, chain[-1], :3, 3]), n=2, axis=0), axis=1)
                for values in (old, new)]
    if velocities[1] > velocities[0] or impulses[1].max() > impulses[0].max() or (
            np.percentile(impulses[1], 95) > .9*np.percentile(impulses[0], 95)):
        return None
    return active, poses, dict(anchor=anchor, masks=len(fields), angular_step_deg=list(map(float, velocities)),
                                wrist_accel_px=[float(np.percentile(item, 95)) for item in impulses])
