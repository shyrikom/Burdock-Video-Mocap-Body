"""Plausibility checks on in-memory monocular poses before Maya resampling.

All transforms are independent world targets. Do not damp the head rotation
or arm channels to compensate for drift elsewhere in the body.
"""
import math


def smooth(x):
    x = min(1., max(0., x))
    return x*x*(3.-2.*x)


def neck_excess(angle, lean):
    # Leave small deviations alone. Give a bent torso more room for a reach.
    limit = math.radians(6. + 7.*smooth(lean/math.radians(50.)))
    # Smooth onset with slope in [0, 1]. Multiplying the excess by a
    # smoothstep can reverse the motion while crossing the threshold.
    excess = angle-limit
    width = math.radians(1.)
    if excess <= -width+1.e-12:
        return 0.
    if excess < width:
        return (excess+width)**2/(4.*width)
    return min(math.radians(32.),excess)


def _settle(data, ids, camera, errors, om):
    """Catch terminal depth drift as the legs extend on two stationary feet."""
    states, world = data['states'], data['world']
    span = max(4, round(.4*data['fps']))
    if not camera or not states or len(world) <= span:
        return {}
    first = len(world)-1-span
    if any(pair != [3, 3] for pair in states[first:]):
        return {}
    if min(errors[-max(2,span//4):]) < math.radians(23.):
        return {}
    bends = data['knee_bend']
    if max(bends[-1]) > math.radians(24.) or sum(bends[first])-sum(bends[-1]) < math.radians(14.):
        return {}

    def pos(row, name):
        return om.MVector(*row[ids[name]][12:15])

    ref = world[first]
    height = pos(ref, 'Hips').y - pos(ref, 'RightFoot').y
    if height < 1.:
        return {}
    for foot in ('LeftFoot','RightFoot'):
        if max((pos(row,foot)-pos(ref,foot)).length() for row in world[first:]) > .04*height:
            return {}
    depth = om.MVector(camera[0][2],0.,camera[2][2])
    if depth.length() < .6:
        return {}
    depth.normalize()
    base = pos(ref,'Hips')
    diff = pos(world[-1],'Hips')-base
    delta = diff*depth
    if not .11*height < abs(delta) < .4*height or abs(delta) < .85*diff.length():
        return {}
    # Keep height and screen-plane travel. Resist only the runaway depth
    # component and corresponding twist, easing in from the last stable pose.
    up = om.MVector(0.,1.,0.)
    limit = .052*height
    for i in range(first+1,len(world)):
        row = world[i]
        drift = (pos(row,'Hips')-base)*depth
        gain = smooth((i-first)/(.55*span))
        offset = depth*((limit*math.tanh(drift/limit)-drift)*gain)
        for key in ('Hips','Spine1','Spine2','Chest'):
            m = row[ids[key]]
            rel = om.MMatrix(m).inverse()*om.MMatrix(ref[ids[key]])
            x = om.MVector(1.,0.,0.)*rel
            yaw = max(-.35,min(.35,math.atan2(-x.z,x.x)))
            turn = om.MQuaternion(.72*gain*yaw,up).asMatrix()
            m[:12] = list(om.MMatrix(m)*turn)[:12]
            m[12:15] = list(pos(row,key)+offset)
        for s,side in enumerate(('Left','Right')):
            # Keep the captured ankle positions when the support solver
            # reconstructs them from hip-relative displacements.
            row[ids[side+'Leg']][12:15] = list(pos(row,side+'Leg')+offset)
            bends[i][s] += .8*gain*(bends[first][s]-bends[i][s])
    return dict(samples=span, depth_cm=offset.length())


def prepare(data, meta, support):
    import maya.api.OpenMaya as om
    ids = {name:i for i,name in enumerate(data['names'])}
    if meta.get('mode') != 'body' or not {'Neck1','Neck2','Head','Chest'} <= ids.keys():
        return {}
    rest = data['neutral']
    def axis(row):
        return (om.MVector(*row[ids['Head']][12:15])-om.MVector(*row[ids['Neck1']][12:15])).normal()
    neutral = axis(rest)
    if neutral.length() < .99:
        return {}
    up = om.MVector(0.,1.,0.)
    inverse = [om.MMatrix(rest[ids[name]]).inverse() for name in ('Chest','Head')]
    def measure(row):
        chest, skull = [inv*om.MMatrix(row[ids[key]]) for inv,key in zip(inverse,('Chest','Head'))]
        expected = (neutral*chest)*.60 + (neutral*skull)*.40
        actual = axis(row)
        if actual.length() < .99 or expected.length() < .5:
            return 0.,0.,None
        return actual.angle(expected), up.angle(up*chest), actual^expected

    world = data['world']
    results = [measure(row) for row in world]
    report = {}
    if support and {'Hips','Spine1','Spine2','LeftFoot','RightFoot','LeftLeg','RightLeg'} <= ids.keys():
        settle = _settle(data,ids,(meta.get('camera') or {}).get('rotation'),[v[0] for v in results],om)
        if settle:
            report['settle'] = settle
            for i in range(len(world)-settle['samples'],len(world)):
                results[i] = measure(world[i])
    count = 0
    peak = 0.
    for row,(angle,lean,normal) in zip(world,results):
        correction = neck_excess(angle,lean)
        if not correction or normal.length() < 1e-6:
            continue
        turn = om.MQuaternion(correction,normal.normal()).asMatrix()
        # Rotate the whole cervical chain around its base once. The head
        # keeps its world orientation, including any independent look.
        root = om.MVector(*row[ids['Neck1']][12:15])
        for key in ('Neck1','Neck2'):
            m = row[ids[key]]
            m[:12] = list(om.MMatrix(m)*turn)[:12]
        shift = None
        for key in ('Neck2','Head'):
            m = row[ids[key]]
            v = om.MVector(*m[12:15])-root
            shift = v*turn-v
            m[12:15] = list(root+v+shift)
        for key in ('HeadEnd','Jaw','LeftEye','RightEye'):
            if key in ids:
                m = row[ids[key]]
                m[12:15] = list(om.MVector(*m[12:15])+shift)
        count += 1
        peak = max(peak,correction)
    report.update(neck_samples=count, max_neck_degrees=math.degrees(peak))
    return report


def pivot_ranges(states, desired, fps, side, length):
    """Short unknown support with the opposite foot lifting. Never bridge flight."""
    i = 0
    while i < len(states):
        if states[i][side] != -1:
            i += 1
            continue
        first = i
        while i < len(states) and states[i][side] == -1:
            i += 1
        if not max(3,round(.12*fps)) <= i-first <= .42*fps:
            continue
        if (any(row[1-side] != 0 for row in states[first:i]) or
                max(pair[side] for pair in desired[first:i]) > .009*length or
                max(pair[1-side] for pair in desired[first:i]) < .025*length):
            continue
        yield first,i


def recover_pivots(rows, goals, states, desired, fps, scale, margin, rest_feet):
    import maya.api.OpenMaya as om
    recovered = []
    for s in (0,1):
        length = sum(rows[0][s]['lengths'])
        for lo,hi in pivot_ranges(states,desired,fps,s,length/scale):
            heels, forward = [], []
            for i in range(lo,hi):
                r = rows[i][s]
                change = om.MMatrix(r['point']).inverse()*om.MMatrix(goals[i][s])
                a = om.MPoint(*r['ankle'])*change
                b = om.MPoint(*r['ball'][12:15])*change
                direction = om.MVector(b.x-a.x,0.,b.z-a.z)
                if direction.length() < .05*length:
                    break
                forward.append(direction.normal())
                heels.append(om.MVector(a.x,0.,a.z)-direction.normal()*(length*.055))
            if len(heels) != hi-lo or not .52 < forward[0].angle(forward[-1]) < 2.1:
                continue
            anchor = heels[len(heels)//2]
            if max((p-anchor).length() for p in heels) > .14*length:
                continue
            vertical = om.MVector(0.,1.,0.)
            bind = rest_feet[s]
            local = vertical*om.MMatrix(bind).inverse() if bind else None
            # Follow the planted heel into the turn without locking foot yaw.
            # Blend only the horizontal adjustment into low entry/exit frames.
            for edge,step,heel in ((lo-1,-1,heels[0]),(hi,1,heels[-1])):
                width = max(1,round(.08*fps))
                for j in range(width):
                    k = edge+j*step
                    if (not 0 <= k < len(states) or any(states[k])
                            or desired[k][s]*scale > .009*length):
                        break
                    shift = (anchor-heel)*smooth((width-j)/(width+1.))
                    goals[k][s][12] += shift.x
                    goals[k][s][14] += shift.z
            for j,heel in enumerate(heels):
                i = lo+j
                goal = goals[i][s]
                weight = smooth(min(j+1,hi-i)/max(1.,.10*fps))
                if local is not None:
                    matrix = om.MMatrix(goal)
                    up = (local*matrix).normal()
                    if .90 < up*vertical < 1.-1.e-8:
                        turn = om.MQuaternion(.76*weight*up.angle(vertical),(up^vertical).normal())
                        goal[:12] = list(matrix*turn.asMatrix())[:12]
                delta = anchor-heel
                goal[12] += delta.x
                goal[14] += delta.z
                goal[13] += margin-max(margin,desired[i][s]*scale)
                desired[i][s] = 0.
            recovered.append(dict(side=s, first=lo, last=hi-1))
    return recovered


def knee_weight(states, index, bend, fps):
    # Do not steer a swinging knee, a deep squat, or a one-frame plant.
    radius = max(1,round(.20*fps))
    if len(states) <= radius:
        return 0.
    # Ramp out over the first part of a squat. A sharp cutoff transfers
    # the entire swivel back to the thigh in just two or three frames.
    weight = smooth((math.radians(72)-bend)/math.radians(52))
    distance = min((abs(index-j) for j in range(max(0,index-radius),min(len(states),index+radius+1))
                    if states[j] != [3,3]),default=radius)
    return weight*smooth(distance/radius)


def supported_swivel(pole, axis, forward, weight, bend):
    # Intersect the vertical toe plane with the plane normal to the leg.
    # Projecting forward directly onto that plane changes its heading in
    # wide lunges, steering knees already aligned with the toe.
    if axis.y >= -.4:
        return 0.
    weight *= smooth((-axis.y-.4)/.38)
    toward = forward.normal()
    toward.y = -(toward*axis)/axis.y
    toward.normalize()
    angle = math.atan2(axis*(pole^toward),pole*toward)
    # Keep normal toe-out. Near extension an errant bend plane can roll
    # the whole thigh inward even though the knee hardly moves in space.
    allowance = math.radians(4+10*smooth((math.degrees(bend)-4.)/14.))
    amount = min(math.radians(72),max(0.,abs(angle)-allowance))
    # A reversed toe cannot reliably disambiguate the direction of rotation.
    weight *= smooth((math.radians(135)-abs(angle))/math.radians(35))
    return math.copysign(weight*amount,angle)
