"""Conform an isolated knee hold to the actual character's skin.

A fixed ankle and a fixed hip only allow the knee to move on one circle.
Swivelling to reach the floor can then slide the knee or even reverse its
travel. For a supported kneel, use the captured knee travel in the floor
plane. Lower the hip by the minimum necessary displacement and solve both
legs with the original foot transforms. Keep hand-bearing poses untouched.
"""
import math

from .contact_track import from_result
from .leg_pose import targets
from .sole_surface import heights
from .support_window import influence, sample_keys as _keys, seed as _seed, restore as _restore


def windows(meta, start, end, fps, source_fps):
    """Return non-overlapping holds with observed feet and room to ease."""
    track = from_result(meta)
    if not track or end <= start:
        return
    first, states = track
    knees = meta.get('knee_contacts') or []
    hands = list(meta.get('palm_contacts') or []) + list(meta.get('fingertip_contacts') or [])
    pad = max(2, math.ceil(.16*source_fps))
    def frame(i):
        return max(start, min(end, start+(i-first)*fps/source_fps))
    for item in knees:
        side, a, b = item['side'], item['start'], item['end']
        if side not in ('l', 'r') or not first <= a < b < first+len(states):
            continue
        if any(min(pair) <= 0 for pair in states[a-first:b-first+1]):
            continue
        if any(h['start'] <= b+pad and h['end'] >= a-pad for h in hands):
            continue
        if any(k is not item and k['start'] <= b+2*pad and k['end'] >= a-2*pad for k in knees):
            continue
        lo, hi = frame(a), frame(b)
        if b == first+len(states)-1:
            hi = end
        if hi-lo < .5:
            continue
        yield item, (frame(a-pad), lo, hi, frame(b+pad))


def knee_on_shin(ankle, length, goal, y):
    """Project the desired horizontal position onto the fixed shin sphere."""
    dx, dz = goal[0]-ankle[0], goal[2]-ankle[2]
    radius2 = length**2-(y-ankle[1])**2
    if radius2 <= 0 or dx*dx+dz*dz < 1.e-12:
        raise ValueError('Колено не достаёт до пола при заданном положении стопы.')
    k = math.sqrt(radius2/(dx*dx+dz*dz))
    return ankle[0]+k*dx, y, ankle[2]+k*dz


def _curves(cmds, layer, pelvis, limbs):
    plugs = [pelvis+'.translate'+a for a in 'XYZ']
    plugs.extend(ctrl+'.rotate'+a for limb in limbs.values()
                 for ctrl in limb['controls'] for a in 'XYZ')
    curves = []
    for p in plugs:
        if not cmds.getAttr(p, keyable=True) or cmds.getAttr(p, lock=True):
            return []
        name = cmds.animLayer(layer, query=True, findCurveForPlug=p)
        if isinstance(name,(list,tuple)):
            name = name[0] if len(name)==1 else None
        if not name:
            return []
        curves.append(name)
    return curves


def fit(layer, target, meta, start, end, fps, source_fps, soles, floor, cancelled,
        skin, unit, pelvis, data, mapping):
    """Return the completed intervals and measured contact samples."""
    spans = list(windows(meta, start, end, fps, source_fps))
    if not spans or not pelvis or not data or mapping is None:
        return [], []
    from maya import cmds as c
    import maya.api.OpenMaya as om
    from .adapter import RigError
    from .support_fk import SupportWriter
    limbs = {s:target['limbs'].get('leg.'+s) for s in 'lr'}
    if not all(limbs.values()):
        return [], []
    curves = _curves(c, layer, pelvis, limbs)
    if not curves:
        return [], []
    transform = om.MMatrix(mapping)
    writer = SupportWriter(layer)
    # MTime.k6000FPS is a display unit. Rounding to 1/6000 s creates
    # duplicate keys next to existing quarter frames at 24 and 30 fps.
    tick = om.MTime(1., om.MTime.kSeconds).asUnits(om.MTime.uiUnit())/om.MTime.ticksPerSecond()
    aim = floor+.08*unit
    def matrix(node):
        return c.xform(node, q=True, ws=True, matrix=True)
    def point(m):
        return om.MVector(*m[12:15])
    def move(t):
        if cancelled():
            raise ValueError('Перенос отменён.')
        c.currentTime(t, update=True)
    def ground(patches):
        values = []
        for mesh, ids in patches:
            vertices = mesh.getPoints(om.MSpace.kWorld)
            values.append(min(vertices[j].y for j in ids)*unit)
        return min(values)
    def collect(side, window, times):
        index = data['names'].index(('Left' if side=='l' else 'Right')+'Shin')
        rows = []
        for t in times:
            move(t)
            refs = {s:[matrix(n) for n in [*limb['joints'], limb['point']]]
                    for s,limb in limbs.items()}
            h, k, a = map(point, refs[side][:3])
            l1, l2 = (h-k).length(), (k-a).length()
            if min(l1, l2) < .5*unit:
                return []
            patches = []
            for mesh, ids in skin[side]:
                vertices = mesh.getPoints(om.MSpace.kWorld)
                near = []
                for i in ids:
                    v = vertices[i]
                    if (om.MVector(v.x,v.y,v.z)*unit-k).length() < .16*(l1+l2):
                        near.append(i)
                if near:
                    patches.append((mesh, near))
            if not patches:
                return []
            sample = min(len(data['world'])-1, max(0., (t-start)*source_fps/fps))
            lo = int(sample)
            left, right = (data['world'][j][index] for j in (lo, min(lo+1,len(data['world'])-1)))
            captured = om.MVector(*[(x+(y-x)*(sample-lo)) for x,y in zip(left[12:15],right[12:15])])*transform
            rows.append(dict(t=t, refs=refs, h=h, k=k, a=a, l1=l1, l2=l2, captured=captured,
                             base=ground(patches), patches=patches, pelvis=matrix(pelvis), feet=heights(soles),
                             weight=influence(t,window), contact=window[1]-tick*.51<=t<=window[2]+tick*.51))
        return rows

    def place(row, side, goal):
        h, k, a = row['h'], row['k'], row['a']
        span = row['l1']+row['l2']
        shift = goal+(h-goal).normal()*row['l1']-h
        if shift.length() > .075*span or (goal-k).length() > .14*span:
            raise ValueError('Слишком большое смещение таза или колена.')
        root = list(row['pelvis'])
        root[12:15] = list(point(root)+shift)
        writer.translate(row['t'], pelvis, root, .0001*unit)
        for s, limb in limbs.items():
            ref = row['refs'][s]
            goals = targets(limb, ref[3], ref, knee_goal=goal if s==side else None)
            writer.leg(row['t'], limb, goals, .001*min(unit,1.))
        return shift

    def solve(rows, side):
        active = [r for r in rows if r['contact']]
        # Follow the source knee *relative* to its contact. A somersault
        # can genuinely turn on the knee, unlike a static landing.
        offset = sum((r['k']-r['captured'] for r in active), om.MVector())/len(active)
        result = []
        def sample(row, y):
            return om.MVector(*knee_on_shin(row['a'], row['l2'], row['captured']+offset, y))
        for row in active+[r for r in rows if not r['contact'] and r['weight']>1.e-6]:
            t, k, a = row['t'], row['k'], row['a']
            move(t)
            if row['contact']:
                goal = sample(row, k.y+aim-row['base'])
            else:
                edge = active[0] if t<active[0]['t'] else active[-1]
                proposal = k+edge['delta']*row['weight']
                goal = a+(proposal-a).normal()*row['l2']
            for attempt in range(3):
                shift = place(row, side, goal)
                low = ground(row['patches'])
                if not row['contact'] or abs(low-aim)<.02*unit or attempt==2:
                    break
                goal = sample(row, goal.y+aim-low)
            row['delta'] = goal-k
            actual = point(matrix(limbs[side]['joints'][1]))
            other = 'r' if side=='l' else 'l'
            adjacent = point(matrix(limbs[other]['joints'][1]))
            previous = (k-point(row['refs'][other][1])).length()
            if ((actual-adjacent).length() < min(.13*(row['l1']+row['l2']), previous-.10*unit)
                    or (row['contact'] and abs(low-aim)>.18*unit)
                    or low < min(floor-.10*unit, row['base'])-.02*unit
                    or any(abs(v-row['feet'][s])>.025*unit for s,v in heights(soles).items())):
                raise ValueError('Не удаётся сохранить опоры.')
            result.append(dict(frame=t, side=side, contact=row['contact'], before_mm=10*(row['base']-floor)/unit,
                               after_mm=10*(low-floor)/unit, hip_mm=10*shift.length()/unit))
        return sorted(result,key=lambda x:x['frame'])

    done, report = [], []
    for item, window in spans:
        side = item['side']
        if not skin.get(side):
            continue
        times, snapshot = _keys(c, curves, window, fps, source_fps, start, tick)
        rows = collect(side, window, times)
        if not rows:
            continue
        try:
            _seed(c, snapshot, times, tick)
            samples = solve(rows, side)
        except (ValueError, RigError):
            if cancelled():
                raise
            _restore(c, snapshot, times, tick)
            continue
        done.append(item)
        report.extend(samples)
    return done, report
