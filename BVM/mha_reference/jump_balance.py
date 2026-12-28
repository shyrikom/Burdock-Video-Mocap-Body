"""Conservative corrections for short jumps in monocular body captures.

All quantities below are in scene units. Operate on the retarget goals,
never on the saved solve or on animation curves after contact fitting.
"""
import math


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def sub(a, b):
    return [x-y for x, y in zip(a, b)]


def horizontal(p):
    return [p[0], 0., p[2]]


def norm(p):
    return math.sqrt(dot(p, p))


def unit(p):
    length = norm(p)
    return [x/length for x in p] if length else [0.]*3


def flights(states, fps, knees):
    i = 0
    while i < len(states):
        if any(states[i]):
            i += 1
            continue
        a = i-1
        while i < len(states) and not any(states[i]):
            i += 1
        if (a < 0 or i == len(states) or not .18 <= (i-a)/fps <= .66
                or any(lo <= i and hi >= a for lo, hi in knees)):
            continue
        yield a, i


def mass_path(data, mapping, count, fps):
    # Segment mass approximation. Only the horizontal departure from
    # constant velocity is used, so world translation cancels out.
    weights = {'Hips': .215, 'Head': .285}
    for side in ('Left', 'Right'):
        for joint, w in zip(('Arm','ForeArm','Hand','Leg','Shin','Foot'),
                            (.0225,.0175,.01,.068,.09,.042)):
            weights[side+joint] = w
    indices = [(data['names'].index(k), w) for k, w in weights.items()]
    samples = []
    for frame in data['world']:
        p = [sum(frame[j][12+k]*w for j,w in indices) for k in range(3)]
        samples.append([sum(p[k]*mapping[4*k+a] for k in range(3)) for a in range(3)])
    path = []
    for i in range(count):
        x = min(len(samples)-1, i*data['fps']/fps)
        lo = int(x)
        hi = min(lo+1, len(samples)-1)
        path.append([a+(b-a)*(x-lo) for a,b in zip(samples[lo],samples[hi])])
    return path


def offsets(states, hips, ankles, toes, mass, depth, fps, knees, length):
    """Return rigid translations and per-leg displacements before the IK fit."""
    n = len(states)
    shift = [[0.]*3 for _ in range(n)]
    feet = [[[0.]*3 for _ in range(2)] for _ in range(n)]
    for a,b in flights(states, fps, knees):
        # Correct a quiet, upright start on the tips of both feet. Translate
        # the entire support interval together, then release during flight.
        hold = max(3, round(.15*fps))
        if (a >= hold and max(p[1] for p in mass[a:b+1]) > mass[0][1]+.035*length
                and all(list(s)==[3,3] for s in states[:hold])
                and all(all(s) for s in states[:max(hold,a-round(.15*fps))])
                and all(any(s) for s in states[:a])
                and not any(not states[i-1][s] and states[i][s]
                            for i in range(1,a+1) for s in (0,1))
                and max(norm(sub(p,mass[0])) for p in mass[:hold]) < .025*length
                and all(hips[0][s][1]-ankles[0][s][1] > .91*length for s in range(2))):
            direction = unit(horizontal([sum(toes[0][s][k]-ankles[0][s][k]
                                             for s in range(2)) for k in range(3)]))
            excess = sum(dot(direction,sub(mass[0],toe)) for toe in toes[0])*.5
            if excess > .035*length:
                advance = min(excess+.065*length,.15*length)
                for i in range(b):
                    t = max(0., (i-a)/(b-a))
                    feet[i] = [[v*advance*(1-t*t*(3-2*t)) for v in direction] for _ in range(2)]

        if max(mass[i][1] for i in range(a,b+1))-max(mass[a][1],mass[b][1]) < .055*length:
            continue
        # Interpolate between support samples only when a split changes
        # in depth and goes materially past BOTH bounding poses. Keep the
        # screen-plane component. Do not turn ordinary strides into blends.
        split = [dot(depth,sub(left,right)) for left,right in ankles[a:b+1]]
        low,high = sorted((split[0],split[-1]))
        overshoot = max(max(split)-high,low-min(split))
        fix = (high-low > .32*length and .135*length < overshoot < .45*length
               and max(abs(e) for e in split) > .65*length)
        bow = []
        for i in range(a+1,b):
            t = (i-a)/(b-a)
            bow.append(horizontal([(1-t)*p+t*q-x for p,q,x in zip(mass[a],mass[b],mass[i])]))
        peak = max(map(norm,bow),default=0.)
        for i in range(a+1,b):
            t = (i-a)/(b-a)
            fade = math.sin(math.pi*t)**2
            if .035*length < peak < .20*length:
                shift[i] = [v*fade*min(.88,.085*length/peak) for v in bow[i-a-1]]
            if not fix:
                continue
            target = split[0]+(split[-1]-split[0])*t
            error = target-split[i-a]
            if error*((max(split)-high)-(low-min(split))) >= 0:
                continue
            delta = max(-.18*length,min(.18*length,.49*fade*error))
            for s,sign in enumerate((1.,-1.)):
                for k in (0,2):
                    feet[i][s][k] += sign*delta*depth[k]
    return shift, feet

def adjust(data, mapping, rotation, fps, knees, rows, goals, roots, states, desired, scale):
    if (not rotation or not mapping or not data.get('world') or
            not list(flights(states, fps, knees))):
        return {}
    view = [rotation[i][2] for i in range(3)]
    if abs(view[1]) > .4:
        return {}
    depth = unit(horizontal([sum(view[j]*mapping[4*j+i] for j in range(3)) for i in range(3)]))
    length = sum(rows[0][0]['lengths'])
    hips = [[r['hip'] for r in row] for row in rows]
    ankles = [[r['ankle'] for r in row] for row in rows]
    toes = [[r['ball'][12:15] for r in row] for row in rows]
    if not set(('Hips','Head')+tuple(side+j for side in ('Left','Right')
               for j in ('Arm','ForeArm','Hand','Leg','Shin','Foot'))).issubset(data['names']):
        return {}
    mass = mass_path(data,mapping,len(rows),fps)
    bias = horizontal(sub(roots[0][12:15],mass[0]))
    mass = [[a+b for a,b in zip(p,bias)] for p in mass]
    shift,feet = offsets(states,hips,ankles,toes,mass,depth,fps,knees,length)
    for i,row in enumerate(rows):
        for k in (0,2):
            roots[i][12+k] += shift[i][k]
        for s,r in enumerate(row):
            g = goals[i][s]
            # When the foot moves inward, preserve hip-ankle distance
            # instead of introducing a false knee bend at the apex.
            if not any(states[i]) and norm(feet[i][s]) > 0:
                leg = sub(ankles[i][s],hips[i][s])
                new = [x+y for x,y in zip(leg,feet[i][s])]
                vertical = dot(leg,leg)-dot(horizontal(new),horizontal(new))
                if vertical>0 and leg[1]<-.45*length:
                    dy = max(-.60*desired[i][s]*scale,
                             min(.08*length,-math.sqrt(vertical)-leg[1]))
                    desired[i][s] += dy/scale
                    g[13] += dy
            for k in (0,2):
                # The reach fit measures the goal relative to the shifted hip.
                # Keep reference matrices unchanged for pole transport.
                r['hip'][k] += shift[i][k]
                g[12+k] += shift[i][k]+feet[i][s][k]
    return dict(max_body=max(map(norm,shift)),initial_balance=norm(feet[0][0]),
                max_flight_foot=max((norm(v) for i,pair in enumerate(feet)
                                     if not any(states[i]) for v in pair),default=0.))
