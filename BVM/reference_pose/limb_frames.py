"""Stable leg roll from a temporal pose prior, with solved endpoints preserved.

The positional knee plane is ill-conditioned at extension. Constructing both
skin frames from cross(thigh, shin) can spin them even when joint positions
barely move. Instead, swing each learned bone frame onto its solved direction.
This retains learned axial rotation and does not filter the pose trajectory.
Call with a temporally estimated native pose, not a noisy framewise roll prior.
"""
import numpy as np
from .grip import world_fk, set_world
from .contact import between


def learned_leg_roll(poses, translation, data):
    poses = np.asarray(poses)
    translation = np.asarray(translation)
    native = np.asarray(data['transforms'])
    if poses.shape != (len(translation), 77, 3, 3):
        raise ValueError('Expected one SOMA pose per translation sample')
    if native.shape != (len(poses), 78, 4, 4):
        raise ValueError('Temporal roll prior must match the solved frame sequence')
    if not all(np.isfinite(v).all() for v in (poses, translation, native)):
        raise ValueError('Non-finite solved pose or temporal prior')
    solved = np.array([world_fk(q, t, data) for q, t in zip(poses, translation)])
    result = poses.copy()
    for i in range(len(result)):
        relative = solved[i, 1, :3, :3] @ native[i, 1, :3, :3].T
        for hip, knee, ankle, toe in ((68, 69, 70, 71), (73, 74, 75, 76)):
            for joint, child in ((hip, knee), (knee, ankle)):
                observed = relative @ (native[i, child, :3, 3] - native[i, joint, :3, 3])
                desired = solved[i, child, :3, 3] - solved[i, joint, :3, 3]
                if min(np.linalg.norm(observed), np.linalg.norm(desired)) < 1e-7:
                    raise ValueError('Degenerate leg segment in temporal prior or solution')
                rotation = between(observed, desired) @ relative @ native[i, joint, :3, :3]
                world = world_fk(result[i], translation[i], data)
                set_world(result[i], world, joint, rotation, data)
            for joint in (ankle, toe):
                world = world_fk(result[i], translation[i], data)
                set_world(result[i], world, joint, solved[i, joint, :3, :3], data)
    return result
