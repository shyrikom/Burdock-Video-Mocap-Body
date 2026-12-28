"""Resolve a contact-induced thigh twist while retaining the solved limb trajectory."""

import numpy as np
from scipy.spatial.transform import Rotation

from .contact import between
from .grip import set_world, world_fk


CHAINS = ((68, 69), (73, 74))


def angular_step(matrices):
    delta = matrices[1:] @ matrices[:-1].swapaxes(-1, -2)
    return np.degrees(Rotation.from_matrix(delta).magnitude())


def twist_profile(world, hip, knee):
    axis = np.asarray(world[:, knee, :3, 3] - world[:, hip, :3, 3], dtype=float)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    swing = np.degrees(np.arccos(np.clip(np.sum(axis[1:] * axis[:-1], axis=1), -1., 1.)))
    transport = np.array([between(a, b) for a, b in zip(axis[:-1], axis[1:])])
    rotation = world[:, hip, :3, :3]
    residual = rotation[1:] @ (transport @ rotation[:-1]).swapaxes(-1, -2)
    twist = np.sum(Rotation.from_matrix(residual).as_rotvec() * axis[1:], axis=1)
    return axis, swing, twist


def propose(params, native, world, state, fps):
    poses = params['poses'].copy()
    changed = np.zeros(len(world), dtype=bool)
    events = []
    if len(world) < 5:
        return poses, changed, events

    radius = max(2, round(fps*.12))
    rate = 30/fps
    pelvis = angular_step(world[:, 1, :3, :3])
    for side, (hip, knee) in enumerate(CHAINS):
        axes, swing, twist = twist_profile(world, hip, knee)
        _, _, source_twist = twist_profile(native['transforms'], hip, knee)
        degrees = np.abs(np.degrees(twist))
        original = np.abs(np.degrees(source_twist))
        foot = state[:, side]
        planted = foot > 0
        entry = [j for j in np.flatnonzero(planted[1:] & (foot[:-1] == 0)) + 1
                 if planted[j:j+3].sum() == 3]
        phase = np.r_[0., np.cumsum(twist)]
        correction = np.zeros(len(phase))
        suspect = (degrees > 47*rate) & (swing < 16*rate) & (pelvis < 18*rate)
        for i in np.flatnonzero(suspect) + 1:
            landing = next((j for j in entry if 0 < j-i <= radius),None)
            if landing is None or foot[i] != 0:
                continue
            # Corroborated quick turns belong to the capture. The input to the
            # contact solver is compared in a neighborhood to allow timing error.
            if original[max(0,i-2):i+1].max() > 22*rate:
                continue
            lo, hi = max(0, i-radius), landing
            # Preserve the moment of contact and the entire planted motion.
            # A change in thigh rotation can alter the procedural skin around
            # the ankle even if every foot joint stays at the same world pose.
            if np.any(foot[lo:hi] != 0):
                continue
            if hi-lo < 4 or correction[lo:hi+1].any():
                continue
            difference = np.linspace(phase[lo], phase[hi], hi-lo+1) - phase[lo:hi+1]
            if np.max(np.abs(difference)) > np.deg2rad(60):
                continue
            correction[lo:hi+1] = difference
            events.append(dict(side=side, index=int(i), source_frame=int(params['source_frames'][i]),
                               window=params['source_frames'][[lo,hi]].tolist(),
                               twist_before_deg=float(degrees[i-1]), raw_near_deg=float(original[max(0,i-2):i+1].max())))

        for i in np.flatnonzero(abs(correction)>1e-8):
            translation = params['translation'][i]
            before = world_fk(poses[i],translation,native)
            turn = Rotation.from_rotvec(axes[i]*correction[i]).as_matrix()
            set_world(poses[i],before,hip,turn@before[hip,:3,:3],native)
            set_world(poses[i],world_fk(poses[i],translation,native),knee,before[knee,:3,:3],native)
            changed[i] = True
    return poses, changed, events
