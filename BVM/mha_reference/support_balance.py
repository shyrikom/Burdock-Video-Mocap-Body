"""Conservative depth priors for side-on support and fast upright turns."""
import math
from .pose_consistency import smooth


def returning_pivots(states, side, fps):
    """Short heel/toe excursions between two full supports, never a step."""
    i = 0
    while i < len(states):
        if states[i][side] not in (1, 2):
            i += 1
            continue
        a = i
        while i < len(states) and states[i][side] in (1, 2):
            i += 1
        if (a > 0 and i < len(states) and states[a-1][side] == states[i][side] == 3
                and i-a <= .20*fps):
            yield a, i


def stabilize(data, meta):
    import maya.api.OpenMaya as om
    ids = {n:i for i,n in enumerate(data['names'])}
    world, rest, fps = data['world'], data['neutral'], data['fps']
    states = data.get('states')
    camera = (meta.get('camera') or {}).get('rotation')
    parts = ('Hips','Spine1','Spine2','Chest','Neck1','Neck2','Head')
    if (not camera or not states or len(states) != len(world) or len(world) < .35*fps
            or abs(camera[1][2]) > .35 or not set(parts+('LeftLeg','RightLeg','LeftFoot',
            'RightFoot','LeftShin','RightShin')) <= ids.keys()):
        return {}
    up = om.MVector(0.,1.,0.)
    depth = om.MVector(camera[0][2],0.,camera[2][2]).normal()

    def point(row, key):
        return om.MVector(*row[ids[key]][12:15])

    lateral = point(rest,'LeftLeg')-point(rest,'RightLeg')
    lateral.y = 0.
    if lateral.length() < 1.:
        return {}
    lateral.normalize()
    forward = lateral^up
    inverse = {k:om.MMatrix(rest[ids[k]]).inverse() for k in parts}

    def delta(row, key):
        return inverse[key]*om.MMatrix(row[ids[key]])

    def blend(row, key, target, amount):
        if amount <= 0.:
            return
        old = delta(row,key)
        q = om.MTransformationMatrix(old.inverse()*target).rotation(asQuaternion=True)
        turn = om.MQuaternion.slerp(om.MQuaternion(),q,amount)
        m = row[ids[key]]
        m[:12] = list(om.MMatrix(m)*turn.asMatrix())[:12]

    def frame(x,y,z):
        return om.MMatrix([*x,0.,*y,0.,*z,0.,0.,0.,0.,1.])

    basis = frame(lateral,up,forward).inverse()
    leg = (point(rest,'LeftLeg')-point(rest,'LeftFoot')).length()
    if leg < 1.:
        return {}
    n = len(world)
    report = {}
    origin = meta['source_frames'][0]
    hands = [p for kind in ('palm_contacts','fingertip_contacts') for p in meta.get(kind) or ()]
    first_hand = min((p['start']-origin for p in hands),default=n)
    last_hand = max((p['end']-origin for p in hands),default=-1)
    # A narrow, still, two-foot profile with simultaneous head roll and
    # off-base drift is poorly constrained along the optical axis.
    start = max(3,round(.24*fps))
    feet = ('LeftFoot','RightFoot')
    side = depth if lateral*depth > 0 else -depth
    front = side^up
    stance = (lateral*side > .94 and first_hand > start and
              all(pair == [3,3] for pair in states[:start]) and
              (point(world[0],feet[0])-point(world[0],feet[1])).length() < .38*leg and
              all((point(row,k)-point(world[0],k)).length() < .04*leg
                  for row in world[:start] for k in feet))
    shifts = [0.]*n

    def profile(i, direction, weight, recovery=None):
        # Reconstruct only the poorly observed component. Keep the visible
        # forward bend and independent nod. Never use wrapped Euler angles.
        row = world[i]
        x,z = side*direction,front*direction
        chest = delta(row,'Chest')
        lean = math.atan2((up*chest)*z, (up*chest)*up)
        gaze = forward*delta(row,'Head')
        pitch = math.atan2(-(gaze*up), gaze*z)
        gap = math.atan2(math.sin(pitch-lean),math.cos(pitch-lean))
        pitch = lean+.56*math.tanh(gap/.56) if recovery is None else pitch
        for key in (parts[1:] if recovery is not None else parts):
            axis = up*delta(row,key)
            angle = math.atan2(axis*z,axis*up)
            if key == 'Head':
                angle = pitch
            elif key.startswith('Neck'):
                angle = .55*lean+.45*pitch
            c,s = math.cos(angle),math.sin(angle)
            target = basis*frame(x,up*c+z*s,z*c-up*s)
            strength = .48 if key == 'Hips' else (.94 if key in parts[4:] else .85)
            if recovery is not None:
                # Counterbalance sideways drift in the spine. Moving the pelvis
                # here can make the observed knee contact unreachable.
                target *= om.MQuaternion(recovery,front).asMatrix()
            blend(row,key,target,weight*strength)

    if stance:
        center = sum(point(world[0],k)*depth for k in feet)*.5
        end = 0
        for i in range(min(first_hand,n)):
            row = world[i]
            if (not any(s > 0 for s in states[i])
                    or any((point(row,k)-point(world[0],k)).length()>.22*leg for k in feet)
                    or lateral*delta(row,'Hips')*side < .80
                    or up*delta(row,'Chest')*up < .42):
                break
            end += 1
        peak = max((abs(lateral*delta(row,'Head')*up) for row in world[:end]), default=0.)
        drift = [point(row,'Hips')*depth-center for row in world]
        if end >= start and peak > .52 and max(map(abs,drift[:end])) > .09*leg:
            # Release smoothly before any hand load, even on a fast takeoff.
            fade = min(first_hand, end+max(2,round(.28*fps)))
            for i in range(fade):
                w = smooth((fade-i)/max(1,fade-end+1))
                profile(i,1,w)
                shifts[i] = -.91*w*max(-.28*leg,min(.28*leg,drift[i]))
            data['stance_guide'] = (list(front),end,fade)
            report['profile_samples'] = fade

    # A kneeling finish has an asymmetric base. Use the loaded knee and
    # opposite ankle, not the trailing toes, to estimate the support center.
    for event in meta.get('knee_contacts') or ():
        if event['end'] < meta['source_frames'][-1] or event['side'] not in ('l','r'):
            continue
        a = max(last_hand+1,event['start']-origin,0)
        s = int(event['side']=='r')
        if a >= n or n-a < .16*fps or not all(p[1-s]==3 for p in states[a:]):
            continue
        facing = lateral*delta(world[-1],'Hips')*side
        if abs(facing) < .91 or abs(lateral*delta(world[-1],'Chest')*side) < .85:
            continue
        knee = ('LeftShin','RightShin')[s]
        base = sum((point(row,knee)+point(row,feet[1-s]))*depth for row in world[a:])/(2*(n-a))
        begin = a
        while begin > last_hand+1 and begin > a-.65*fps and any(v>0 for v in states[begin-1]):
            begin -= 1
        if max(abs(lateral*delta(row,'Head')*up) for row in world[begin:]) < .56:
            continue
        for i in range(begin,n):
            w = smooth((i-begin)/max(1.,.48*fps))
            drift = (point(world[i],'Hips')*depth-base)*(side*depth)
            profile(i,1 if facing>0 else -1,w,.16*math.tanh(drift/(.16*leg)))
        report['kneel_samples'] = n-begin
        break
    if report:
        data['balance_depth'] = shifts
        return report
    if hands or meta.get('knee_contacts'):
        return {}

    # Keep the heading and gaze lead through a turn. Reduce excessive bank
    # only in upright spinning motion, without constraining inverted poses.
    span = max(2,round(.40*fps))
    hips = [forward*delta(row,'Hips') for row in world]
    turns = [i for i in range(span,n) if hips[i]*hips[i-span] < -.5]
    if not turns:
        return {}
    # Bound the influence of a turn in longer takes. A later deliberate
    # look or foot roll should not be affected by an earlier spin.
    weights = [0.]*n
    j = 0
    for i,row in enumerate(world):
        while j+1 < len(turns) and turns[j] < i:
            j += 1
        distance = min(max(0,turns[j]-span-i,i-turns[j]),
                       abs(i-turns[max(j-1,0)]))
        weights[i] = smooth((1.25-distance/fps)/.30)
        if not weights[i]:
            continue
        head = delta(row,'Head')
        gaze = forward*head
        x = up^gaze
        weight = smooth((up*delta(row,'Hips')*up-.72)/.23)*smooth((x.length()-.6)/.27)
        weight *= weights[i]*smooth((up*head*up-.25)/.40)
        if not weight:
            continue
        x.normalize()
        tilt = math.asin(max(-1.,min(1.,-gaze*up)))
        angle = .32*math.tanh(tilt/.32)
        z = (x^up)*math.cos(angle)-up*math.sin(angle)
        target = basis*frame(x,z^x,z)
        blend(row,'Head',target,.78*weight)
        for key in ('Neck1','Neck2'):
            blend(row,key,target,.38*weight)
    report['turn'] = True
    data['turn_support'] = [w*smooth((up*delta(row,'Hips')*up-.72)/.23)
                            for w,row in zip(weights,world)]
    # final_contacts may share the lists with result.json metadata.
    data['states'] = states = [list(pair) for pair in states]
    for s,key in enumerate(feet):
        for a,b in returning_pivots(states,s,fps):
            if min(weights[a:b]) < 1.:
                continue
            before,after = world[a-1],world[b]
            if (point(before,key)-point(after,key)).length() > .02*leg:
                continue
            base = om.MMatrix(before[ids[key]])
            def deviation(row):
                q = om.MTransformationMatrix(base.inverse()*om.MMatrix(row[ids[key]])).rotation(asQuaternion=True)
                return 2*math.acos(min(1.,abs(q.w)))
            if deviation(after) > .07 or max(map(deviation,world[a:b])) > .55:
                continue
            if max(abs(point(row,key).y-point(before,key).y) for row in world[a:b]) > .025*leg:
                continue
            toe = ids.get(('Left','Right')[s]+'ToeBase')
            for i in range(a,b):
                if toe is not None:
                    world[i][toe][:12] = before[toe][:12]
                states[i][s] = 3
                world[i][ids[key]][:12] = list(base)[:12]
            report['held_pivots'] = report.get('held_pivots',0)+1
    return report


def pivot_corrections(samples, fps):
    """Smooth only the excess swivel on a loaded leg. No edits in flight."""
    radius = max(1, round(.10*fps))
    result = []
    for i, value in enumerate(samples):
        if not value:
            result.append(0.)
            continue
        # Zero padding tapers both contact edges. Never average opposite signs.
        total = 0.
        for step in (-1,1):
            for distance in range(1,radius+1):
                j = i+step*distance
                if not 0<=j<len(samples) or samples[j]*value <= 0.:
                    break
                total += samples[j]*(radius+1-distance)
        mean = (total+value*(radius+1))/(radius+1)**2
        result.append(math.copysign(min(abs(value),abs(mean)),value))
    # A large correction on just the last support frame would snap back
    # on release. Limit angular speed in both directions, also at cut edges.
    limit = math.radians(90.)/fps
    for indices in (range(len(result)),reversed(range(len(result)))):
        previous = 0.
        for i in indices:
            value = result[i]
            space = limit+abs(previous) if previous*value >= 0. else max(0.,limit-abs(previous))
            result[i] = previous = math.copysign(min(abs(value),space),value)
    return result


def heel_rolls(data):
    """Find low heel-to-toe pivots at source rate, before any Maya resampling.

    A short zero in the contact classifier may be a step. Require the other
    leg to carry weight, the ankle to stay put and the sole to have no lift
    arc. A pivot may change heading, so never merge the two support anchors.
    """
    weights = data.get('turn_support')
    if not weights:
        return []
    states, heights = data['states'], data['sole_clearance']
    ids = {key:i for i,key in enumerate(data['names'])}
    if len(heights) != len(states) or len(weights) != len(states):
        return []
    rolls = []
    for side,prefix in enumerate(('Left','Right')):
        keys = [prefix+name for name in ('Leg','Shin','Foot','ToeBase')]
        if not all(k in ids for k in keys):
            continue
        def point(i, joint):
            return data['world'][i][ids[keys[joint]]][12:15]
        length = math.dist(point(0,0),point(0,1))+math.dist(point(0,1),point(0,2))
        if length <= 0.:
            continue
        for a in range(1,len(states)):
            if states[a-1][side] != 2 or states[a][side] != 0:
                continue
            b = a+1
            while b < len(states) and states[b][side] == 0:
                b += 1
            if b >= len(states) or states[b][side] != 1 or b-a > .16*data['fps']:
                continue
            span = range(a-1,b+1)
            ankle = point(a-1,2)
            if any(states[i][1-side] <= 0 or weights[i] < .75 or
                   math.dist(ankle,point(i,2)) > .05*length for i in span):
                continue
            if any(heights[i][side] > .02*length or
                   heights[i][side] > heights[i-1][side]+.002*length for i in range(a,b)):
                continue
            def heading(i):
                x,_,z = point(i,2)
                u,_,v = point(i,3)
                return u-x,v-z
            directions = [heading(i) for i in span]
            if min(math.hypot(*v) for v in directions) < .06*length:
                continue
            angles = [math.atan2(x*v-z*u,x*u+z*v)
                      for (x,z),(u,v) in zip(directions,directions[1:])]
            yaw = abs(sum(angles))
            if .30 < yaw < 1.4 and sum(map(abs,angles)) < yaw+.10:
                rolls.append((side,a,b))
    return rolls


def pivot_swivels(rows, goals, states, data, fps, fit, lift, rolling=()):
    """Transport the flexion plane to each solved leg, keeping both endpoints fixed."""
    weights = data.get('turn_support')
    if not weights:
        return {}
    import maya.api.OpenMaya as om
    from .pose_consistency import knee_weight
    out = {}
    for side in range(2):
        samples = [0.]*len(rows)
        for i,row in enumerate(rows):
            w = weights[min(len(weights)-1,round(i*data['fps']/fps))]
            if w <= 0. or (states[i][side] <= 0 and (i,side) not in rolling):
                continue
            r = row[side]
            h,k,a = (om.MVector(*m[12:15]) for m in r['reference'][:3])
            axis = (a-h).normal()
            pole = k-h-axis*((k-h)*axis)
            length = sum(r['lengths'])
            if pole.length() < .055*length:
                continue
            goal = list(goals[i][side])
            goal[13] += lift[i][side]
            change = om.MMatrix(r['point']).inverse()*om.MMatrix(goal)
            ankle = om.MPoint(*a)*change
            ball = om.MPoint(*r['ball'][12:15])*change
            toe = om.MVector(ball.x-ankle.x,0.,ball.z-ankle.z)
            hip = om.MVector(*r['hip'])+om.MVector(*fit['offsets'][i])
            leg = om.MVector(ankle.x,ankle.y,ankle.z)-hip
            normal = leg.normal()
            if toe.length() < .05*length or normal.y > -.55:
                continue
            toe.y = -(toe*normal)/normal.y
            toe.normalize()
            pole = pole.normal().rotateBy(om.MQuaternion(axis,normal))
            angle = math.atan2(normal*(pole^toe),pole*toe)
            # Preserve toe-out and skip swaps. Taper off for crouches or a
            # nearly straight leg and avoid doubling the two-foot prior.
            l1,l2 = r['lengths']
            bend = math.acos(max(-1.,min(1.,(leg*leg-l1*l1-l2*l2)/(2*l1*l2))))
            w *= smooth((bend-.25)/.32)*smooth((1.57-bend)/.42)
            w *= smooth((1.50-abs(angle))/.50)*(1.-knee_weight(states,i,r['angle'],fps))
            amount = min(math.radians(14.),max(0.,abs(angle)-math.radians(17.)))
            samples[i] = math.copysign(amount*w,angle)
        for i,value in enumerate(pivot_corrections(samples,fps)):
            if abs(value) > 1.e-5:
                out[i,side] = value
    return out


def shift_support(data, mapping, camera, fps, rows, roots):
    """Shift hips after foot locking. Leave fixed contact goals in world space."""
    shifts = data.get('balance_depth')
    if not shifts or not mapping or not camera:
        return
    direction = [sum(camera[j][2]*mapping[4*j+i] for j in (0,2)) for i in (0,2)]
    guide = data.get('stance_guide')
    for i,row in enumerate(rows):
        t = min(len(shifts)-1,i*data['fps']/fps)
        j = int(t)
        if guide and t < guide[2]:
            front,end,fade = guide
            # Keep the flexing knees on the visible plane through takeoff.
            direction3 = [sum(front[q]*mapping[4*q+k] for q in (0,2)) for k in range(3)]
            for r in row:
                r['stance'] = (direction3,.82*smooth((fade-t)/max(1,fade-end+1)))
        amount = shifts[j]+(t-j)*(shifts[min(j+1,len(shifts)-1)]-shifts[j])
        for k,scale in zip((0,2),direction):
            roots[i][12+k] += scale*amount
            for leg in row:
                leg['hip'][k] += scale*amount
