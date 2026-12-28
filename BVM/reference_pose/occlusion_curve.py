"""Local joint rotation paths with boundary velocities from visible samples."""
import numpy as np
from scipy.spatial.transform import Rotation


def _bounded_tangent(rate, travel):
    # The exterior velocity describes the entrance to the gap. Its linear
    # extrapolation should not create a full extra turn inside a long gap.
    limit = 2.*np.linalg.norm(travel) + np.deg2rad(14.)
    return rate * min(1., limit/max(np.linalg.norm(rate), 1.e-9))


def between_observations(rotations, first, last, visible, influence=1.):
    """Interpolate local joint rotations, retaining the two observed endpoints.

    Work in rotation-vector coordinates relative to the first orientation.
    Read velocity only from a neighbour on the visible side of each anchor.
    Frames are sampled uniformly in source time.
    """
    distance = last-first
    if distance < 2:
        return np.empty((0, 3, 3))
    base = Rotation.from_matrix(rotations[first])
    finish = Rotation.from_matrix(rotations[last])
    delta = base.inv()*finish
    travel = delta.as_rotvec()
    entry = exit = travel
    if first > 0 and visible[first-1]:
        previous = Rotation.from_matrix(rotations[first-1])
        rate = -(base.inv()*previous).as_rotvec()*distance
        entry = travel + influence*(_bounded_tangent(rate, travel)-travel)
    # The derivative at the exit lives at the last rotation. Transport it
    # through the same log map used by the Hermite curve at both endpoints.
    # Near the log-map cut the shortest arc is more reliable than a tangent.
    if last+1 < len(rotations) and visible[last+1] and np.linalg.norm(travel) < np.deg2rad(170.):
        following = Rotation.from_matrix(rotations[last+1])
        velocity = (finish.inv()*following).as_rotvec()
        epsilon = 1.e-3
        advanced = delta*Rotation.from_rotvec(epsilon*velocity)
        rate = (advanced.as_rotvec()-travel)*distance/epsilon
        exit = travel + influence*(_bounded_tangent(rate, travel)-travel)
    u = np.arange(1, distance, dtype=float)[:, None]/distance
    values = (3.-2.*u)*u*u*travel + u*(1.-u)**2*entry - u*u*(1.-u)*exit
    return (base*Rotation.from_rotvec(values)).as_matrix()
