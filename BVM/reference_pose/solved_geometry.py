"""Verify the layout at the boundary between the native decoder and cached poses."""
import numpy as np


def check_solved_geometry(params, geometry, motion, *, accept_legacy_root=False):
    """SOMA stores one extra, synthetic root only in the transform hierarchy."""
    w = motion['transforms']
    q = params['poses']
    j = geometry['joints_camera']
    frames = params['source_frames']
    if (q.ndim != 4 or q.shape[2:] != (3,3) or
            w.shape != (len(q), q.shape[1]+1, 4, 4) or
            frames.shape != (len(q),) or
            not np.array_equal(geometry['source_frames'], frames) or
            len(geometry['vertices_camera']) != len(q)):
        raise ValueError('Кадры меша, исходных поз и скелета не согласованы.')
    if j.shape == q.shape[:2]+(3,):
        return
    # 0.50.28 wrote the translation column of *all* transforms after a
    # successful body fit. Only recover a cache with this exact signature.
    if (accept_legacy_root and j.shape == w.shape[:2]+(3,) and
            np.array_equal(j, w[..., :3, 3]) and np.all(j[:,0] == 0.)):
        geometry['joints_camera'] = j[:,1:].copy()
        return
    raise ValueError('В кадрах захвата нарушена структура суставов SOMA. Пересчитайте отрезок.')
