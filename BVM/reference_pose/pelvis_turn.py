"""Keep ankle targets and the input knee bend plane during a pelvis turn."""

import numpy as np


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1.e-12)


def anchored_knee(hip, knee, ankle, new_hip):
    """Transport the knee's bend plane and solve the two fixed leg lengths."""
    upper = np.linalg.norm(knee-hip, axis=-1)
    lower = np.linalg.norm(ankle-knee, axis=-1)
    old_axis = _unit(ankle-hip)
    new_axis = _unit(ankle-new_hip)
    pole = _unit(knee-hip-old_axis*np.sum((knee-hip)*old_axis, axis=-1, keepdims=True))
    bend = np.cross(old_axis, new_axis)
    transport = np.cross(bend, pole)
    projection = np.sum(old_axis*new_axis, axis=-1, keepdims=True)
    across = pole+transport+np.cross(bend, transport)/np.maximum(1.+projection, 1.e-9)
    distance = np.linalg.norm(ankle-new_hip, axis=-1)
    shortest = abs(upper-lower)+1.e-7
    longest = upper+lower-1.e-7
    reach = np.clip(distance, shortest, longest)
    x = (upper**2-lower**2+reach**2)/(2.*reach)
    radius = np.sqrt(np.maximum(upper**2-x**2, 0.))
    target = new_hip+new_axis*x[...,None]+across*radius[...,None]
    return target, abs(distance-reach)
