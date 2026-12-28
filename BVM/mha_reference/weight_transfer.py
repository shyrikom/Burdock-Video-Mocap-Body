"""Estimate load from supported motion without knowing the action or the prop.

We use an approximate segment mass distribution and the point-mass centre of
pressure model (https://underactuated.mit.edu/humanoids.html). We cannot
measure forces, carried mass or angular momentum from a monocular recording.
The estimate gates small depth corrections, never overrides the image plane,
and is withheld for unreliable motion or other points of support.
"""
import math

from .pose_consistency import smooth
from .support_stance import _dot, _length, _sub, _horizontal

_SIDES = ('Left', 'Right')


def _add(a,b):
    return [x+y for x,y in zip(a,b)]


def _mul(v,s):
    return [x*s for x in v]


def _mid(a,b):
    return _mul(_add(a,b),.5)


def _mix(a,b,t):
    return [x+(y-x)*t for x,y in zip(a,b)]


def _clip(x,lo=0.,hi=1.):
    return max(lo,min(hi,x))


def mass_center(points):
    """Rough normalized weights for an adult body. Resolve segments, not joint counts."""
    hip = _mid(*(points[s+'Leg'] for s in _SIDES))
    shoulders = _mid(*(points[s+'Arm'] for s in _SIDES))
    result = _add(_mul(_mix(hip,shoulders,.48),.43), _mul(points['Head'],.08))
    for s in _SIDES:
        # The relative location of segment mass is measured from the proximal joint.
        for a,b,f,mass in (('Arm','ForeArm',.44,.028), ('ForeArm','Hand',.43,.016),
                           ('Hand','Hand',0.,.006), ('Leg','Shin',.43,.138),
                           ('Shin','Foot',.43,.043), ('Foot','ToeBase',.48,.014)):
            result = _add(result,_mul(_mix(points[s+a], points.get(s+b,points[s+a]), f),mass))
    return result


def _kinematics(path,fps):
    # A centred short window suppresses landmark noise. One-sided differences
    # at the endpoints keep constant-speed motion free of false acceleration.
    n = len(path)
    r = min((n-1)//2,max(1,round(.115*fps)))
    if r < 1:
        return [([0.]*3,[0.]*3)]*n
    step = fps/r
    result = []
    for i in range(n):
        j = max(r,min(i,n-1-r))
        a,b,c = path[j-r],path[j],path[j+r]
        velocity = _mul(_sub(c,a),.5*step)
        accel = _mul(_sub(_add(c,a),_mul(b,2.)),step*step)
        result.append((velocity,accel))
    return result


def _soften(series, radius):
    n = len(series)
    result = []
    for i in range(n):
        weights = [(j,radius+1-abs(i-j)) for j in range(max(0,i-radius),min(n,i+radius+1))]
        result.append(sum(w*series[j] for j,w in weights)/sum(w for _,w in weights))
    return result


def _contacts(meta, count):
    # Source frame numbers need not start at zero or be contiguous.
    frames = meta.get('source_frames') or range(count)
    spans = []
    for kind in ('palm_contacts','fingertip_contacts','knee_contacts'):
        for event in meta.get(kind) or ():
            spans.append((event.get('start',-math.inf),event.get('end',math.inf)))
    if len(frames) != count:
        return [True]*count
    return [any(a <= f <= b for a,b in spans) for f in frames]


def _foot(points,side,state,length,forward):
    """A heel, ball or full sole represented by an axis and a rounded margin."""
    ankle = points[side+'Foot']
    toe = points.get(side+'ToeBase', ankle)
    direction = _horizontal(_sub(toe,ankle)) or forward
    ball = _clip(math.hypot(toe[0]-ankle[0],toe[2]-ankle[2])/length,.10,.20)
    lo,hi = {1:(ball-.015,ball+.04), 2:(-.06,.005)}.get(state,(-.06,ball+.04))
    return [_mul(direction,lo),_mul(direction,hi)]


def _rotated(v,mapping):
    # Remove the uniform scale from the source-to-rig transform. Displacements
    # are in leg lengths so that centimetres, metres and different rigs agree.
    scale = math.hypot(mapping[0],mapping[2])
    if scale < 1.e-9:
        return [0.]*3
    return [sum(v[j]*mapping[4*j+i] for j in (0,2))/scale for i in range(3)]


def _nearest(point,segments):
    """Project onto a convex hull of at most four support points in the ground plane."""
    def cross(a,b):
        return a[0]*b[2]-a[2]*b[0]
    best,loss = None,math.inf
    for i,a in enumerate(segments):
        for j,b in enumerate(segments[:i]):
            ab,ap = _sub(b,a),_sub(point,a)
            t = _clip((ab[0]*ap[0]+ab[2]*ap[2])/max(1.e-12,ab[0]**2+ab[2]**2))
            q = _mix(a,b,t)
            d = math.hypot(q[0]-point[0],q[2]-point[2])
            if d < loss:
                best,loss = q,d
            for c in segments[:j]:
                ac = _sub(c,a)
                area = cross(ab,ac)
                if abs(area) < 1.e-10:
                    continue
                u,v = cross(ap,ac)/area,cross(ab,ap)/area
                if min(u,v) >= 0 and u+v <= 1:
                    return point
    return best or point


def _analytic_sample(points,states,length,center,velocity,acc,turn,blocked):
    if blocked:
        return dict(kind='other')
    if any(state not in (0,1,2,3) for state in states):
        return dict(kind='unknown')
    legs = [j for j,state in enumerate(states) if state > 0]
    if not legs:
        return dict(kind='air')
    hip = _mid(points['LeftLeg'],points['RightLeg'])
    side = _horizontal(_sub(points['LeftLeg'],points['RightLeg']))
    if side is None or points['Head'][1] < hip[1]+.25*length:
        return dict(kind='unknown')
    forward = [-side[2],0.,side[0]]
    feet = [points[s+'Foot'] for s in _SIDES]
    axes = [_foot(points,_SIDES[j],states[j],length,forward) for j in (0,1)]
    # Normalize gravity to an approximate human leg length. Gravity enters
    # only as a soft motion cue, not a calibrated measurement of scene scale.
    g = length*11.6
    h = max(0.,center[1]-min(feet[j][1] for j in legs)+.08*length)
    response = h/max(.5*g,g+acc[1])
    pressure = _mul(_sub(_sub(center,hip),_mul(acc,response)),1./length)
    pressure[1] = 0.
    speed = _length(velocity)/length
    reliability = (smooth((1.65-speed)/1.15)*smooth((.70-_length(acc)/g)/.54)
                   *smooth((3.6-turn)/2.7))
    if len(legs) == 1:
        share = 1.-legs[0]
        kind = 'left' if share else 'right'
    else:
        centres = [_add(_mul(_sub(p,hip),1./length),_mid(*axis)) for p,axis in zip(feet,axes)]
        diff = _sub(*centres)
        diff[1] = 0.
        width = _length(diff)
        share = _clip(_dot(_sub(pressure,centres[1]),diff)/max(width*width,1.e-8))
        if width < .12 or reliability < .10:
            share = None
        kind = 'both'
    return dict(kind=kind, share=share, pressure=pressure, axes=axes,
                confidence=reliability, speed=speed)


def analyse(data,meta):
    """One chronological estimate for all frames, including flight and unscored frames."""
    world,states,fps = data['world'],data.get('states'),data['fps']
    n = len(world)
    if not states or len(states)!=n or n<3 or fps<=0:
        return None
    ids = {name:i for i,name in enumerate(data['names'])}
    keys = ['Head']+[s+k for s in _SIDES for k in ('Leg','Shin','Foot','Arm','ForeArm','Hand')]
    if not all(k in ids for k in keys):
        return None
    keys += [s+'ToeBase' for s in _SIDES if s+'ToeBase' in ids]
    def points(row):
        return {name:row[ids[name]][12:15] for name in keys}
    rest = points(data['neutral'])
    length = .5*sum(_length(_sub(rest[s+a],rest[s+b])) for s in _SIDES
                    for a,b in (('Leg','Shin'),('Shin','Foot')))
    if length < 1.e-7:
        return None
    poses = [points(row) for row in world]
    centers = [mass_center(p) for p in poses]
    kinematics = _kinematics(centers,fps)
    width = max(1,round(.065*fps))
    filtered = [list(zip(*[_soften(x,width) for x in zip(*series)])) for series in zip(*kinematics)]
    directions = [_horizontal(_sub(p['LeftLeg'],p['RightLeg'])) for p in poses]
    blocked = _contacts(meta,n)
    samples = []
    for i,p in enumerate(poses):
        a,b = max(0,i-width),min(n-1,i+width)
        turn = (math.acos(_clip(_dot(directions[a],directions[b]),-1.,1.))*fps/(b-a)
                if directions[a] and directions[b] else math.inf)
        sample = _analytic_sample(p,states[i],length,centers[i],filtered[0][i],filtered[1][i],turn,blocked[i])
        samples.append(sample)
    camera = (meta.get('camera') or {}).get('rotation')
    depth = None
    if camera and len(camera)==3 and all(len(row)==3 for row in camera) and abs(camera[1][2]) < .6:
        depth = _horizontal([row[2] for row in camera])
    return dict(samples=samples,depth=depth,length=length,fps=fps)


def _depth_error(sample,relative,hips,states,depth,length,mapping):
    mid = _mid(*hips)
    hull = []
    for leg,state in enumerate(states):
        if state <= 0:
            continue
        ankle = _mul(_add(_sub(hips[leg],mid),relative[leg]),1./length)
        hull.extend(_add(ankle,_rotated(v,mapping)) for v in sample['axes'][leg])
    pressure = _rotated(sample['pressure'],mapping)
    delta = _sub(_nearest(pressure,hull),pressure)
    # A narrow strip around the sole is legitimate. Correct only the part
    # poorly observed by this camera. An off-axis lean is never erased.
    error = _dot(delta,depth)
    distance = math.hypot(delta[0],delta[2])
    margin = .067
    if distance <= margin:
        return 0.
    along = error*(1.-margin/distance)
    return .085*math.tanh(along/.105)*smooth((distance-margin)/.055)


def _taper(weights,fps,states):
    """Prevent a constraint from snapping on at the first or last contact."""
    radius = max(2,round(.14*fps))
    out = [0.]*len(weights)
    i = 0
    while i < len(weights):
        if weights[i] <= 0.:
            i += 1
            continue
        end = i+1
        mask = tuple(s>0 for s in states[i])
        while (end<len(weights) and weights[end]>0.
               and tuple(s>0 for s in states[end]) == mask):
            end+=1
        if end-i >= max(3,round(.18*fps)):
            for j in range(i,end):
                a = 1. if i==0 else smooth((j-i)/radius)
                b = 1. if end==len(weights) else smooth((end-1-j)/radius)
                out[j] = min(a,b)*weights[j]
        i=end
    return out


def _bounded_curve(desired, bounds, length, fps):
    """Smooth in rig units subject to reach and explicit zeroes at support changes.

    A bidirectional speed limit propagates tight reach bounds to adjacent
    frames, avoiding a pop when a knee suddenly reaches extension. Both
    passes only shrink the corrections, never overshoot a hard constraint.
    """
    limit = .25*length/fps
    values = list(desired)
    for iteration in range(2):
        values = [_clip(v,lo,hi) for v,(lo,hi) in zip(values,bounds)]
        for span in (range(1,len(values)),range(len(values)-2,-1,-1)):
            for i in span:
                other = values[i-span.step]
                # Zero is always allowed. An opposite sign on the next
                # sample may attenuate, but must never reverse this target.
                if values[i]>0.:
                    values[i] = min(values[i],max(0.,other+limit))
                else:
                    values[i] = max(values[i],min(0.,other-limit))
        if not iteration:
            values = _soften(values,max(1,round(.075*fps)))
    return values


def estimate_load(sample):
    """Qualitative load only. Avoid implying measured forces or precise percentages."""
    if sample['kind']!='both':
        return sample['kind']
    share = sample.get('share')
    if share is None:
        return 'both'
    return 'favor_left' if share > .68 else ('favor_right' if share < .32 else 'both')


def fit(data, payload, rows, states, mapping, reserved=()):
    """Move the pelvis in depth within reach, keeping planted targets fixed.

    The free leg travels with the pelvis. Return that displacement separately
    so the FK writer and the sole solver receive the very same targets.
    """
    field = data.get('weight_transfer')
    if not field or not mapping or field['depth'] is None:
        return None
    depth = _horizontal(_rotated(field['depth'],mapping))
    if not depth:
        return None
    fps = payload['fps']
    n = len(states)
    errors,weights = [],[]
    track = field['samples']
    for i,(pair,row) in enumerate(zip(states,rows)):
        j = min(len(track)-1,round(i*field['fps']/fps))
        sample = track[j]
        if (not sample.get('confidence') or (reserved and reserved[i])
                or (data.get('balance_depth') and abs(data['balance_depth'][j]) > 1.e-5)
                or (data.get('turn_support') and data['turn_support'][j]>.1)
                or pair!=data['states'][j]):
            weights.append(0.)
            errors.append(0.)
            continue
        length = .5*sum(map(sum,payload['lengths'][i]))
        rel = payload['relative'][i]
        if length<=0. or any(v[1]>=0. for v,state in zip(rel,pair) if state>0):
            weights.append(0.)
            errors.append(0.)
            continue
        error = _depth_error(sample,rel,[r['hip'] for r in row],pair,depth,length,mapping)
        margin = 1. if 3 in pair else .48
        errors.append(error*length)
        weights.append(margin*sample['confidence'])
    width = max(1,round(.085*fps))
    smooth_errors = _soften(errors,width)
    fade = _taper(weights,fps,states)
    desired,bounds = [],[]
    scale = .5*sum(map(sum,payload['lengths'][0]))
    for i,(distance,w,pair) in enumerate(zip(smooth_errors,fade,states)):
        move = distance*w
        low,high = (-.085*scale*w,.085*scale*w)
        for v,lens,state in zip(payload['relative'][i],payload['lengths'][i],pair):
            if state<=0 or not w:
                continue
            # Saturate the correction at the remaining horizontal reach.
            start = _dot(v,depth)
            room = max(0.,(.998*sum(lens))**2-_dot(v,v))
            reach = math.sqrt(max(0.,start*start+room))
            low = max(low,start-reach)
            high = min(high,start+reach)
        bounds.append((low,high))
        desired.append(move)
    result = _bounded_curve(desired,bounds,scale,fps)
    if max(map(abs,result),default=0.) < 1.e-4*scale:
        return None
    offsets = [_mul(depth,d) for d in result]
    for i,(offset,pair) in enumerate(zip(offsets,states)):
        if not result[i]:
            continue
        payload['trajectory'][i] = _add(payload['trajectory'][i],offset)
        for j,state in enumerate(pair):
            if state <= 0:
                continue
            v = payload['relative'][i][j]
            a,b = payload['lengths'][i][j]
            corrected = _sub(v,offset)
            payload['relative'][i][j] = corrected
            # Preserve the flexion residual of the incoming solve. A target
            # with a different limb length can still be lifted by sole_fit.
            delta = (_dot(corrected,corrected)-_dot(v,v))/(2.*a*b)
            old = payload['angles'][i][j]
            payload['angles'][i][j] = math.acos(_clip(math.cos(old)+delta,-1.,1.))
    return offsets


_LABELS = {
    'left':'Опора на левую ногу', 'right':'Опора на правую ногу',
    'favor_left':'Больше веса слева', 'favor_right':'Больше веса справа',
    'both':'Опора на обе ноги', 'air':'Без опоры', 'other':'Опора на руку или колено',
    'unknown':'Опора не определена',
}


def caption(runs,start,frame):
    """A saved layer can be old, muted, outside its range or still loading."""
    if frame is None or start is None or not isinstance(runs,list):
        return ''
    index = round(frame-start)
    lo,hi = 0,len(runs)
    try:
        while lo<hi:
            mid = (lo+hi)//2
            a,b,key = runs[mid]
            if index < a:
                hi = mid
            elif index > b:
                lo = mid+1
            else:
                return _LABELS.get(key,'')
    except (ValueError,TypeError):
        return ''
    return ''


def _runs(labels,fps):
    # Do not invent a contact during a one-frame flight. Debounce only the
    # *preferred side* of the same unbroken double support.
    stable = list(labels)
    i = 0
    while i<len(labels):
        end = i+1
        while end<len(labels) and labels[i]==labels[end]:
            end += 1
        if labels[i] in ('favor_left','favor_right') and end-i < max(2,round(.09*fps)):
            stable[i:end] = ['both']*(end-i)
        i=end
    out = []
    for i,key in enumerate(stable):
        if not out or out[-1][-1]!=key:
            out.append([i,i,key])
        else:
            out[-1][1]=i
    return out


def summary(data,payload,rows,states,mapping,fit,unit,stance,depth,stationary):
    """Store only compact, frame-relative labels in the animation layer."""
    field = data['weight_transfer']
    labels = []
    shifts = []
    for i,row in enumerate(rows):
        j = min(len(field['samples'])-1,round(i*field['fps']/payload['fps']))
        sample = field['samples'][j]
        shift = [0.]*3
        for offsets in (stance,depth):
            if offsets:
                shift = _add(shift,offsets[i])
        shifts.append(_length(shift)/unit)
        kind = estimate_load(sample)
        if sample.get('share') is not None and sample['kind']=='both' and mapping is not None:
            # The fitted pelvis and ankle goals can differ from the raw
            # capture. Estimate the balance of the result displayed in Maya.
            length = .5*sum(map(sum,payload['lengths'][i]))
            hip = _mid(row[0]['hip'],row[1]['hip'])
            residual = _sub(fit['offsets'][i],shift)
            pressure = _add(_mul(_rotated(sample['pressure'],mapping),length),residual)
            centres = []
            for limb,r in enumerate(row):
                axis = _rotated(_mid(*sample['axes'][limb]),mapping)
                v = _add(_sub(r['hip'],hip),payload['relative'][i][limb])
                centres.append(_add(v,_mul(axis,length)))
            diff = _sub(*centres)
            diff[1] = 0.
            if _length(diff)>.12*length:
                share = _dot(_sub(pressure,centres[1]),diff)/_dot(diff,diff)
                kind = estimate_load(dict(kind='both',share=share))
        labels.append(kind)
    return dict(runs=_runs(labels,payload['fps']),frames=sum(x>.05 for x in shifts),
                max_shift_cm=max(shifts,default=0.),
                anchor_shift_cm=_length(stationary.get('anchor',()))/unit if stationary else 0.)
