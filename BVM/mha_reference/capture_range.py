"""Plan a capture and its inference context on the original video frame grid."""

from collections import deque


def fast_pose(config):
    return bool(config.get('pose_request') and not any(
        config.get(option) for option in ('exchange', 'trunk_evidence', 'knee_bend', 'arm_directions')
    ))


def shot_boundaries(source, first, last, count, check_cancel):
    """Return the first frame of each probable hard cut in the interval."""
    import cv2
    import numpy as np

    def distance(a, b):
        return np.mean(cv2.absdiff(a, b).max(axis=2) > 38)

    video = cv2.VideoCapture(str(source))
    cuts = []
    images = deque(maxlen=6)
    changes = deque(maxlen=5)
    start = max(0, first-3)
    stop = min(count-1, last+2)
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame in range(start, stop+1):
            check_cancel()
            ok, image = video.read()
            if not ok:
                break
            thumbnail = cv2.resize(image, (192,108), interpolation=cv2.INTER_AREA)
            if images:
                changes.append(distance(images[-1], thumbnail))
            images.append(thumbnail)
            if len(images) < images.maxlen:
                continue
            edge = frame-2
            if not first < edge <= last:
                continue
            change = changes[2]
            # A fixed camera can hide a splice in the background. In that
            # case require two nearly stationary samples on each side and
            # confirm the new image persists beyond the candidate edge.
            nearby = max(changes[0], changes[1], changes[3], changes[4])
            same_view = change > .035 and change > 6*max(.004, nearby)
            different_view = change > .48 and change > 2*nearby
            if (same_view or different_view) and distance(images[0], images[-1]) > .7*change:
                cuts.append(edge)
    finally:
        video.release()
    return cuts


def capture_intervals(config, check_cancel):
    """Return capture ranges and a context that stays on the chosen shot."""
    requested = tuple(config['frames'])
    first, last = requested
    fps = float(config['fps'])
    count = int(config.get('count', last + 1))
    length = last - first + 1
    if fast_pose(config):
        focus = int(config['pose_request']['pose_frame'])
        if not first <= focus <= last:
            raise ValueError('Кадр позы находится вне выбранного диапазона.')
        # Read a few extra frames only for finding cuts. Inference stays on
        # the selected shot and never grows beyond the short requested window.
        start, stop = max(0, first-7), min(count-1, last+7)
        cuts = shot_boundaries(config['source'], start, stop, count, check_cancel)
        left = max([start, *(cut for cut in cuts if cut <= focus)])
        right = min([stop, *(cut-1 for cut in cuts if cut > focus)])
        width = min(length, right-left+1)
        lo = max(left, min(focus-width//2, right-width+1))
        interval = (lo, lo+width-1)
        return [interval], interval

    extra = 0
    if config.get('support', True) and not config.get('track_guide') and length <= round(1.6*fps):
        extra = max(0, min(count, round(2.6*fps)+1) - length)
    # Foot support before the selected action supplies an initial floor and
    # planted-foot evidence. Keep some following context for release/landing.
    start = max(0, min(first - round(extra*2/3), count-length-extra))
    stop = min(count-1, start+length+extra-1)
    cuts = shot_boundaries(config['source'], start, stop, count, check_cancel)
    edges = [first, *(i for i in cuts if first < i <= last), last+1]
    shots = list(zip(edges, (i-1 for i in edges[1:])))
    pose = config.get('pose_request')
    if pose:
        focus = int(pose['pose_frame'])
        shots = [shot for shot in shots if shot[0] <= focus <= shot[1]]
        if not shots:
            raise ValueError('Кадр позы находится вне выбранного диапазона.')
        if shots[0][1]-shots[0][0] < 7:
            # Borrow more nearby evidence on this shot if the optional
            # analysis window offers it, without crossing the splice.
            shot_start = max([start, *(i for i in cuts if i <= focus)])
            shot_stop = min([stop, *(i-1 for i in cuts if i > focus)])
            width = min(length, shot_stop-shot_start+1)
            lo = max(shot_start, min(focus-width//2, shot_stop-width+1))
            shots = [(lo, lo+width-1)]
    if len(shots) != 1:
        return shots, requested
    first, last = shots[0]
    context = (max([start, *(i for i in cuts if i <= first)]),
               min([stop, *(i-1 for i in cuts if i > last)]))
    return shots, context


def source_slice(available, first, last):
    """Locate the exact inclusive source interval, including every frame."""
    import numpy as np

    available = np.asarray(available)
    start = int(np.searchsorted(available, first))
    interval = slice(start, start + last-first+1)
    if not np.array_equal(available[interval], np.arange(first, last+1)):
        raise ValueError('В обработке отсутствуют кадры выбранного диапазона.')
    return interval
