"""Calibrate one stationary stance against both visible knees before foot locking.

No per-frame search or inference. Evaluate two-bone geometry at a small set
of bent poses. Keep the original anchors unless the observed legs agree.
"""
import math

from .support_stance import _basis, _dot, _frame, _length, _sub


def _unit(v):
    length = _length(v)
    if length < 1.e-8:
        return None
    return [x/length for x in v]


def _projector(mapping, camera):
    if not camera or camera.get('orthographic') or not mapping:
        return None
    view,eye = camera.get('rotation'),camera.get('position')
    if not view or not isinstance(eye,(list,tuple)) or len(eye) != 3 or not all(
            isinstance(v,(float,int)) and math.isfinite(v) for v in eye):
        return None

    def direction(v):
        return [sum(v[j]*mapping[j*4+i] for j in range(3)) for i in range(3)]

    axes = [_unit(direction(axis)) for axis in zip(*view)]
    if len(axes) != 3 or not all(axes):
        return None
    origin = [v+x for v,x in zip(direction(eye),mapping[12:15])]

    def project(point):
        x,y,z = (_dot(_sub(point,origin),axis) for axis in axes)
        return [-x/z,y/z] if z < -1.e-6 else None
    return project


def _knee(v, lengths, front):
    """Predict the knee relative to the hip using the same plane as leg_pose."""
    a,b = lengths
    d = _length(v)
    if not abs(a-b) < d < a+b:
        return None
    along = (a*a-b*b+d*d)/(2.*d)
    radius = math.sqrt(max(0.,a*a-along*along))
    x,_,z = front
    pole = _unit([-x*v[1],x*v[0]+z*v[2],-z*v[1]])
    if not pole:
        return None
    return [u*along/d+t*radius for u,t in zip(v,pole)]


def _observed(samples, angles, fps, source_fps):
    valid = []
    for i,pair in enumerate(angles):
        if min(pair) < math.radians(75):
            continue
        row = samples[min(len(samples)-1,round(i*source_fps/fps))]
        if min(v[2] for v in row[4:10]) < .70:
            continue
        directions = []
        for s in (0,1):
            h,k,a = (row[j+s][:2] for j in (4,6,8))
            directions.extend((_unit(_sub(k,h)),_unit(_sub(k,a))))
        if all(directions):
            valid.append((i,directions))
    if len(valid) < max(3,round(.16*fps)):
        return []
    if len(valid) > 9:
        return [valid[round(j*(len(valid)-1)/8)] for j in range(9)]
    return valid


def calibrate(data, rows, payload, mapping):
    """Only relax a suspicious fore-aft split when both shins support it."""
    base = data['stationary_support']
    samples = data.get('pose_observations')
    project = _projector(mapping,data.get('support_camera'))
    if not samples or not project:
        return base
    selected = _observed(samples,payload['angles'],payload['fps'],data['fps'])
    if not selected:
        return base
    left,front = _basis(base,mapping)
    if not left:
        return base
    length = .5*sum(map(sum,payload['lengths'][0]))
    ankles = [[a+b for a,b in zip(leg['hip'],v)]
              for leg,v in zip(rows[0],payload['relative'][0])]
    gap = _sub(*ankles)
    width,split = _dot(gap,left),_dot(gap,front)
    if (length <= 0. or not .06*length < abs(split) < .23*length
            or not .36*length < width < .8*length or abs(base['slope']) < .24):
        return base

    def score(stance):
        errors = []
        for i,observed in selected:
            lens = payload['lengths'][i]
            fit = _frame(payload['relative'][i],lens,payload['angles'][i],
                         left,front,stance,length)
            if not fit:
                return None
            delta,rel,bends,planes,lift = fit
            residual = 0.
            for s in (0,1):
                hip = [a+b for a,b in zip(rows[i][s]['hip'],delta)]
                hip[1] += lift
                v = list(rel[s])
                v[1] -= lift
                knee = _knee(v,lens[s],planes[s][0])
                if knee is None:
                    return None
                h,k,a = [project([x+y for x,y in zip(hip,d)]) for d in ((0.,0.,0.),knee,v)]
                if not h or not k or not a:
                    return None
                for j,origin in enumerate((h,a)):
                    projected = _unit(_sub(k,origin))
                    if not projected:
                        return None
                    # Squared chord error is invariant to focal length,
                    # camera principal point and projected limb lengths.
                    residual += (.4,.6)[j]*(1.-_dot(projected,observed[2*s+j]))
            errors.append(residual)
        return sum(errors)/len(errors)

    initial = score(base)
    if initial is None or initial < .01:
        return base
    best,loss = base,initial
    # Shorten the stagger in symmetric steps around the support midpoint.
    # Limit width changes and reuse the exact same offset at every frame.
    for reduction in (.5,.75,1.):
        dz = -.5*split*reduction
        limit = min(.04*length,.075*width)
        dx = max(-limit,min(limit,dz/base['slope']))
        anchor = [dx*x+dz*z for x,z in zip(left,front)]
        for relax in (0.,.35,.65):
            for spread in (1.,.88,.76):
                trial = dict(base,anchor=anchor,relax=relax,splay=base['splay']*spread)
                value = score(trial)
                if value is None:
                    continue
                cost = value+.45*(_length(anchor)/length)**2+.012*relax**2
                if cost < loss:
                    best,loss = trial,cost
    return best if loss < .80*initial else base
