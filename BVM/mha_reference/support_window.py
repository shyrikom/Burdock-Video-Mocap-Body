"""Sample original and scene frames, then restore only the attempted support correction."""
import math


def influence(time, window):
    begin, lo, hi, finish = window
    if lo <= time <= hi:
        return 1.
    if time <= begin or time >= finish:
        return 0.
    s = (time-begin)/(lo-begin) if time < lo else (finish-time)/(finish-hi)
    return s*s*(3.-2.*s)


def sample_keys(c, curves, window, fps, source_fps, start, tick):
    """Snapshot only the FK curves on the new override layer, including subframes."""
    begin, lo, hi, finish = window
    times = {begin, lo, hi, finish}
    times.update(k/4. for k in range(math.ceil(begin*4), math.floor(finish*4)+1))
    times.update(start+i*fps/source_fps for i in range(
        math.ceil((begin-start)*source_fps/fps), math.floor((finish-start)*source_fps/fps)+1))
    snapshot = {}
    bounds = (round(begin/tick)*tick-tick*.25, round(finish/tick)*tick+tick*.25)
    for curve in curves:
        ts = c.keyframe(curve, q=True, time=bounds, tc=True) or []
        vs = c.keyframe(curve, q=True, time=bounds, vc=True) or []
        times.update(ts)
        snapshot[curve] = list(zip(ts, vs))
    return sorted(set(round(t/tick)*tick for t in times)), snapshot


def seed(c, snapshot, times, tick):
    # Each solve needs the unedited FK prior. Insert all missing samples
    # first so interpolation from a previously solved key cannot change a
    # yet-to-be-processed pose, especially through Euler discontinuities.
    for curve, keys in snapshot.items():
        existing = {round(t/tick) for t,v in keys}
        extra = [(t, c.keyframe(curve, q=True, eval=True, time=(t,t))[0])
                 for t in times if round(t/tick) not in existing]
        for t,v in extra:
            c.setKeyframe(curve, time=t, value=v, inTangentType='linear', outTangentType='linear')


def restore(c, snapshot, times, tick):
    """Discard a rejected trial, including new keys, without undoing the user's action."""
    bounds = (times[0]-tick*.25, times[-1]+tick*.25)
    for curve, keys in snapshot.items():
        old = {round(t/tick) for t,v in keys}
        # Keep the original animation curve and its UUID, even when the
        # hold occupies the whole shot. Removing all its keys deletes it.
        for t in c.keyframe(curve, q=True, time=bounds, tc=True) or []:
            if round(t/tick) not in old:
                c.cutKey(curve, time=(t,t), clear=True)
        for t, v in keys:
            c.keyframe(curve, edit=True, time=(t,t), absolute=True, valueChange=v)
