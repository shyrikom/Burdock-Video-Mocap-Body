"""Read the source-frame contact states stored in a body result."""

import math


def from_result(result):
    frames = result.get('source_frames') or []
    states = result.get('foot_contacts')
    if not frames or not isinstance(states, list) or len(states) != len(frames):
        return None
    first = frames[0]
    if type(first) is not int or any(frame != first + i for i, frame in enumerate(frames)):
        return None
    if any(not isinstance(pair, list) or len(pair) != 2
           or any(type(value) is not int or value not in (-1, 0, 1, 2, 3) for value in pair)
           for pair in states):
        return None
    return first, tuple(tuple(pair) for pair in states)


def support_lanes(result):
    """Return source-aligned lanes. Unmarked hand and knee frames have no estimate."""
    feet = from_result(result)
    if feet is None:
        return None
    first, states = feet
    lanes = [('Лев. стопа', tuple(s[0] for s in states)),
             ('Прав. стопа', tuple(s[1] for s in states))]
    specifications = (
        (('Лев. кисть','Прав. кисть'), ('palm_contacts','fingertip_contacts'), (4,5)),
        (('Лев. колено','Прав. колено'), ('knee_contacts',), (6,)),
    )
    count = len(states)
    for labels,keys,codes in specifications:
        for side,label in zip(('l','r'),labels):
            values = [-1]*count
            for key,value in zip(keys,codes):
                for contact in result.get(key) or ():
                    if not isinstance(contact,dict) or contact.get('side')!=side:
                        continue
                    start,end = contact.get('start'),contact.get('end')
                    if type(start) is not int or type(end) is not int:
                        continue
                    lo,hi = max(0,start-first),min(count,end-first+1)
                    if lo<hi:
                        values[lo:hi] = [value]*(hi-lo)
            if any(value>=0 for value in values):
                lanes.append((label,tuple(values)))
    return first, tuple(lanes)


def maya_sample_times(intervals, side, first, start, end, source_fps, fps, fade_seconds=.12):
    """Include both Maya and original fractional samples around each hold."""
    times = set()
    pad = math.ceil(source_fps * fade_seconds)
    for item in intervals:
        if item['side'] != side:
            continue
        first_sample = item['start']-pad
        last_sample = item['end']+pad
        frame_times = [round(start+(i-first)*fps/source_fps, 8) for i in range(first_sample,last_sample+1)]
        times.update(frame_times)
        times.update(range(math.ceil(frame_times[0]),math.floor(frame_times[-1])+1))
    return sorted(time for time in times if start <= time <= end)


def inside(source, intervals, side):
    return any(item['side'] == side and item['start']-1.e-5 <= source <= item['end']+1.e-5
               for item in intervals)
