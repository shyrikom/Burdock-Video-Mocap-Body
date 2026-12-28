"""Support phases with two planted feet and correlated left/right leg motion.

A depth ambiguity can produce lateral drift that follows compression, even
when both legs bend together. Detect it from the legs in the calibrated
character frame. Preserve the preceding load bias, turns and side steps.
"""
import math
from statistics import median

from .pose_consistency import smooth


def _dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def _sub(a, b):
    return [x-y for x,y in zip(a,b)]


def _length(v):
    return math.sqrt(_dot(v,v))


def _horizontal(v):
    length = math.hypot(v[0],v[2])
    if length < 1.e-8:
        return None
    return [v[0]/length,0.,v[2]/length]


def profile(data, camera):
    """Fit a pair of load-bearing legs on one stationary contact interval."""
    if (not camera or len(camera)!=3 or any(len(row)!=3 for row in camera)
            or data.get('balance_depth') or data.get('turn_support') or abs(camera[1][2]) > .45):
        return None
    frames = data['world']
    bends = data.get('knee_bend')
    states = data.get('states')
    if (len(frames) < max(6,round(.40*data['fps'])) or not states or len(states) != len(frames)
            or any(pair != [3,3] for pair in states)
            or not bends or len(bends) != len(frames)
            or any(abs(a-b) > math.radians(23) for a,b in bends)):
        return None
    compression = [.5*(a+b) for a,b in bends]
    low,high = min(compression),max(compression)
    if high-low < math.radians(32) or high < math.radians(48):
        return None
    folded = low+.55*(high-low)
    ids = {name:i for i,name in enumerate(data['names'])}
    sides = ('Left','Right')
    if not all(s+k in ids for s in sides for k in ('Leg','Shin','Foot')):
        return None

    def pos(row, key):
        return row[ids[key]][12:15]

    def across(row, name):
        return _sub(pos(row,'Left'+name),pos(row,'Right'+name))

    rest = data['neutral']
    left = _horizontal(across(rest,'Leg'))
    depth = _horizontal([row[2] for row in camera])
    if not left or not depth or abs(_dot(left,depth)) < .67:
        return None
    front = [-left[2],0.,left[0]]
    length = sum(_length(_sub(pos(rest,'Left'+a),pos(rest,'Left'+b)))
                 for a,b in (('Leg','Shin'),('Shin','Foot')))
    if length < 1.e-6:
        return None

    # Reject a step, a lunge, a loaded side bend or a turn. A spread stance
    # with modest depth disagreement can receive a single fixed stance fit.
    angles, errors = [], []
    for row,pair,flexion in zip(frames,bends,compression):
        hips = _horizontal(across(row,'Leg'))
        feet = across(row,'Foot')
        width = _dot(feet,left)
        if (not hips or _dot(hips,left) < .94 or not .22*length < width < .81*length
                or abs(_dot(feet,front)) > min(.22*length,.42*width)):
            return None
        if any(_length(_sub(pos(row,s+'Foot'),pos(frames[0],s+'Foot'))) > .05*length
               for s in sides):
            return None
        errors.append(.5*sum(_dot(_sub(pos(row,s+'Leg'),pos(row,s+'Foot')),left)
                              for s in sides)/length)
        if flexion < folded or min(pair) < math.radians(32):
            continue
        if all(s+'Hand' in ids for s in sides):
            reach = sum(_dot(_sub(pos(row,s+'Hand'),pos(row,s+'Leg')),left) for s in sides)*.5
            if abs(reach) > .32*length:
                return None
        # The paired bend planes preserve the performer's natural toe-out.
        # A single near-straight knee is too ill-conditioned to use as a pole.
        headings = []
        for s,sign in zip(sides,(1.,-1.)):
            h,k,a = (pos(row,s+j) for j in ('Leg','Shin','Foot'))
            axis,upper = _sub(a,h),_sub(k,h)
            ratio = _dot(upper,axis)/max(1.e-12,_dot(axis,axis))
            pole = _sub(upper,[v*ratio for v in axis])
            if _dot(pole,front) <= .04*length:
                return None
            headings.append(math.atan2(sign*_dot(pole,left),_dot(pole,front)))
        angles.append(sum(headings)*.5)
    if (len(angles) < max(2,round(.12*data['fps'])) or max(map(abs,errors)) > .24
            or max(map(abs,errors)) < .04 or max(errors)-min(errors) > .30):
        return None
    # Require the drift to grow with compression. Preserve a pre-existing
    # weight bias and genuine weight transfers from one side to the other.
    upper = [e for e,t in zip(errors,compression) if t <= low+.20*(high-low)]
    lower = [e for e,t in zip(errors,compression) if t >= folded]
    baseline = median(upper)
    bottom = median(lower)
    amplitude = bottom-baseline
    if (len(upper) < max(2,round(.06*data['fps'])) or abs(amplitude) < .03
            or abs(bottom) < abs(baseline)+.02
            or sum((e-baseline)*amplitude > 0. for e in lower) < .90*len(lower)):
        return None
    # A transfer from one leg to the other, or a drift unrelated to leg
    # compression, must not be interpreted as a depth artefact.
    # Look for sustained reversal under load. A single noisy frame near
    # extension is not evidence that the performer changed supporting legs.
    if (abs(baseline) > .09 or baseline*bottom < 0. and abs(baseline) > .035
            or any(e*bottom < 0. and abs(e)>.035 for e in lower)):
        return None
    # A purposeful sidestep or independent side lean should not be fitted to
    # a symmetric bend. Check the complete path, including the rise.
    mean_f,mean_e = sum(compression)/len(compression),sum(errors)/len(errors)
    f = [v-mean_f for v in compression]
    e = [v-mean_e for v in errors]
    if _dot(f,e)**2 < .50*_dot(f,f)*_dot(e,e):
        return None
    splay = median(angles)
    if not -.06 < splay < .91:
        return None
    return dict(left=left, slope=_dot(depth,front)/_dot(depth,left),
                bias=baseline if abs(baseline)>.035 else 0.,
                splay=max(0.,min(.70,splay)))


def _bend_targets(relative, shifted, lengths, angles, fitted):
    """Keep compression, and redistribute bend across the new hip-to-ankle rays.

    Reusing the two original bend angles asks the solver to restore the
    original sideways bias. Infer a common height from the measured flexion
    instead. Both feet must remain reachable, including at full extension.
    """
    heights, limits = [], []
    for old,new,(a,b),angle in zip(relative,shifted,lengths,angles):
        def height(v, bend):
            d2 = a*a+b*b+2.*a*b*math.cos(bend)
            return v[1]+math.sqrt(max(0.,d2-v[0]**2-v[2]**2))
        original = height(old,angle)
        if fitted:
            # Preserve part of the original compression on the recalibrated
            # stance, while limiting the height change on a short-legged rig.
            change = height(new,angle)-original
            original += .5*max(-.04*(a+b),min(.04*(a+b),change))
        heights.append(original)
        limits.append(height(new,math.radians(5)))
    lift = min(sum(heights)*.5,min(limits))
    result = []
    for v,(a,b) in zip(shifted,lengths):
        d2 = v[0]**2+(v[1]-lift)**2+v[2]**2
        result.append(math.acos(max(-1.,min(1.,(d2-a*a-b*b)/(2.*a*b)))))
    return result,lift


def _frame(rel, lens, angles, left, front, stance, length):
    # Move along the horizontal camera ray unless reliable projected legs
    # support a smaller depth change. Foot offsets are constant for the take.
    error = .5*sum(_dot(v,left) for v in rel)+stance.get('bias',0.)*length
    if abs(error) > .26*length or any(min(pair) <= 0. for pair in lens):
        return None
    side = error-.006*length*math.tanh(error/(.05*length))
    depth = side*stance['slope']
    depth -= max(-.065*length,min(.065*length,depth*stance.get('relax',0.)))
    delta = [side*x+depth*z for x,z in zip(left,front)]
    anchor = stance.get('anchor',(0.,0.,0.))
    shifted = [[a-d+sign*b for a,d,b in zip(v,delta,anchor)]
               for v,sign in zip(rel,(1.,-1.))]
    if any(v[1] >= 0. or math.hypot(v[0],v[2]) >= .94*sum(pair)
           for v,pair in zip(shifted,lens)):
        return None
    requested,lift = _bend_targets(rel,shifted,lens,angles,'anchor' in stance)
    strength = (.96 if 'anchor' in stance else .90)*smooth((min(angles)-.32)/.89)
    spread = math.tan(stance['splay'])
    planes = [([z+sign*spread*x for x,z in zip(left,front)],strength)
              for sign in (1.,-1.)]
    return delta,shifted,requested,planes,lift


def _basis(stance,mapping):
    left = _horizontal([sum(stance['left'][j]*mapping[4*j+i] for j in (0,2))
                        for i in range(3)])
    return (left,[-left[2],0.,left[0]]) if left else (None,None)


def center(payload, stance, mapping):
    """Return world-space root corrections and matched knee planes for the IK fit.

    Only the trial solver inputs change. The writer applies the same constant
    stance offsets to the foot targets without changing the FK references.
    """
    if not stance or not mapping:
        return None
    left,front = _basis(stance,mapping)
    if not left:
        return None
    length = .5*sum(map(sum,payload['lengths'][0]))
    if length < 1.e-6:
        return None
    offsets, planes, bends, relative = [], [], [], []
    for rel,lens,angles in zip(payload['relative'],payload['lengths'],payload['angles']):
        fit = _frame(rel,lens,angles,left,front,stance,length)
        if not fit:
            return None
        delta,shifted,requested,plane,_ = fit
        planes.append(plane)
        offsets.append(delta)
        bends.append(requested)
        relative.append(shifted)
    payload['relative'] = relative
    payload['angles'] = bends
    payload['trajectory'] = [[x+d for x,d in zip(p,t)] for p,t in zip(payload['trajectory'],offsets)]
    payload['balanced_stance'] = True
    return offsets,planes


def phases(data,camera,estimate):
    """Find stable intervals within a take, independently of hand visibility."""
    frames = data['world']
    states = data.get('states')
    bends = data.get('knee_bend')
    count = len(frames)
    if (not states or not bends or len(states)!=count or len(bends)!=count
            or not camera or not estimate or not estimate.get('depth')):
        return []
    def usable(i):
        return (states[i]==[3,3] and estimate['samples'][i]['kind']=='both'
                and not (data.get('balance_depth') and data['balance_depth'][i])
                and not (data.get('turn_support') and data['turn_support'][i]>.1))
    result = []
    i = 0
    while i<count:
        if not usable(i):
            i+=1
            continue
        a = i
        while i<count and usable(i):
            i+=1
        segment = dict(world=frames[a:i],states=states[a:i],knee_bend=bends[a:i],
                       names=data['names'],neutral=data['neutral'],fps=data['fps'])
        fit = profile(segment,camera.get('rotation'))
        if fit:
            fit.update(start=a,end=i)
            result.append(fit)
    return result


def influence(phase,t,count,fps):
    if t<phase['start'] or t>=phase['end']:
        return 0.
    fade = max(2.,.18*fps)
    a = 1. if phase['start']==0 else smooth((t-phase['start'])/fade)
    b = 1. if phase['end']==count else smooth((phase['end']-1-t)/fade)
    return min(a,b)


def mid_take(payload,segments,mapping,source_rate,count):
    """Ease into double support. Only a full stationary take may re-fit foot anchors."""
    n = len(payload['relative'])
    offsets = [[0.,0.,0.] for _ in range(n)]
    planes = [[None,None] for _ in range(n)]
    reserved = [False]*n
    for phase in segments:
        left,front = _basis(phase,mapping)
        if not left:
            continue
        length = .5*sum(map(sum,payload['lengths'][0]))
        if length<=1.e-6:
            continue
        first = max(0,math.ceil(phase['start']*payload['fps']/source_rate))
        last = min(n,math.ceil(phase['end']*payload['fps']/source_rate))
        batch = []
        for i in range(first,last):
            t = min(count-1,i*source_rate/payload['fps'])
            w = influence(phase,t,count,source_rate)
            if not w:
                continue
            rel,lens,angles = (payload[k][i] for k in ('relative','lengths','angles'))
            fit = _frame(rel,lens,angles,left,front,phase,length)
            if not fit:
                batch = []
                break
            delta,_,_,guides,_ = fit
            move = [v*w for v in delta]
            shifted = [_sub(v,move) for v in rel]
            target,_ = _bend_targets(rel,shifted,lens,angles,False)
            batch.append((i,move,shifted,[a+w*(b-a) for a,b in zip(angles,target)],
                          [(axis,s*w) for axis,s in guides]))
        for i,move,shifted,target,guide in batch:
            offsets[i],planes[i],reserved[i] = move,guide,True
            payload['relative'][i],payload['angles'][i] = shifted,target
            payload['trajectory'][i] = [v+d for v,d in zip(payload['trajectory'][i],move)]
    return (offsets,planes,reserved) if any(reserved) else None
