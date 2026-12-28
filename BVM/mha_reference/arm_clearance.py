"""Clear the character's own hands from the floor and face on free swings.

Only rotate a verified FK shoulder. Keep the captured bend and finger pose,
and taper the correction over time. Hand supports are excluded. The head
envelope is conservative, so ignore grazing contacts and limit the turn.
"""
import itertools
import math


def envelope(minimum, blocked, rate, scale=.113):
    """Smooth the *correction* around a contact, with a hard lower bound."""
    n = len(minimum)
    result = list(minimum)
    if not n or not max(minimum):
        return result
    # Near a blocked frame, acceleration smoothing alone may overshoot
    # the largest required turn. Cap it per independent gesture.
    caps=[0.]*n
    left=0
    for right in range(n+1):
        if right==n or blocked[right]:
            if right>left:
                caps[left:right]=[max(minimum[left:right])]*(right-left)
            if right<n:
                result[right]=0.
            left=right+1
    # Projected relaxation for squared velocity + squared acceleration.
    r = max(1., min(6., rate*scale))
    vel, accel = .5*r*r, .55*r**4
    for _ in range(100):
        change = 0.
        for indices in (range(n), reversed(range(n))):
            for i in indices:
                if blocked[i]:
                    result[i] = 0.
                    continue
                a, b = 1., 0.
                if i:
                    a += vel
                    b += vel*result[i-1]
                if i+1<n:
                    a += vel
                    b += vel*result[i+1]
                if i>=2:
                    a += accel
                    b += accel*(2*result[i-1]-result[i-2])
                if i+2<n:
                    a += accel
                    b += accel*(2*result[i+1]-result[i+2])
                if i and i+1<n:
                    a += 4*accel
                    b += 2*accel*(result[i-1]+result[i+1])
                val = min(caps[i],max(minimum[i], b/a))
                change = max(change, abs(val-result[i]))
                result[i] = val
        if change < 1.e-6:
            break
    return result


def protected(meta, start, end, fps, side):
    first = meta['source_frames'][0]
    rate = meta['fps']
    contacts = [s for name in ('palm_contacts','fingertip_contacts') for s in meta.get(name) or []
                if s['side']==side]
    return [any(s['start']-.14*rate <= first+(t-start)*rate/fps <= s['end']+.14*rate
                for s in contacts) for t in range(start,end+1)]


def directions(om):
    # Supporting planes include diagonal directions to avoid treating an
    # empty corner of a head bounding box as a collision.
    return [om.MVector(*v).normal() for v in itertools.product(range(-2,3),repeat=3)
            if max(map(abs,v))==1 or tuple(sorted(map(abs,v)))==(0,1,2)]


def floor_turn(points, shoulder, outward, floor, margin, unit):
    """Find the smallest upward swing clearing *all* digits."""
    if not points or min(p.y for p in points)>=floor-.12*unit:
        return 0.
    height = shoulder.y-floor-margin
    if height<=0:
        return 0.
    angle=0.
    for point in points:
        d=point-shoulder
        if -d.y<=height:
            continue
        horiz=d*outward
        # y(phi) = y(0)*cos(phi) + horizontal*sin(phi)
        length=math.hypot(d.y,horiz)
        if length>height:
            angle=max(angle,math.acos(height/length)-math.atan2(horiz,-d.y))
    return min(angle,math.radians(42.))


def _planes(head, directions):
    return [(n,max(n*p for p in head)) for n in directions]


def _penetration(points, planes, margin):
    """Count points inside a shrunken hull. Early-out separated planes."""
    active=points
    for normal,limit in planes:
        edge=limit-margin
        active=[p for p in active if p*normal<edge]
        if not active:
            break
    return len(active)


def _center(points, om):
    return sum(points,om.MVector())/len(points)


def face_turn(points, head, shoulder, elbow, outward, unit, normals, om):
    """Use some humeral twist to limit elbow movement as the wrist clears."""
    if not points or not head:
        return None,0.
    for axis in (1,0,2):
        lo,hi=min(p[axis] for p in head),max(p[axis] for p in head)
        if min(p[axis] for p in points)>hi or max(p[axis] for p in points)<lo:
            return None,0.
    center=_center(points,om)
    relative=center-_center(head,om)
    planes=_planes(head,normals)
    planes.sort(key=lambda x:x[1]-x[0]*center)
    count=_penetration(points,planes,.4*unit)
    if count<max(3,.004*len(points)):
        return None,0.
    # The arm turns away from the face, with a bias toward its own side.
    arm=(elbow-shoulder).normal()
    radius=(center-shoulder).normal()
    # A hand just under the chin needs a downward exit. An axial twist
    # there can lift the fingers back into the jaw during the release.
    under=max(0.,min(1.,(-relative.normal().y-.25)*2.5))
    direction=relative.normal()+outward*(.85-.50*under)
    axis=(radius^direction).normal()
    axis=(axis+arm*((axis*arm)*1.4*(1.-under))).normal()
    if axis.length()<.9:
        return None,0.
    # Move each supporting plane into the unedited arm's frame. This also
    # makes the feasibility check independent of Euler representations.
    def clear(angle):
        inverse=om.MQuaternion(-angle,axis)
        test=[]
        for n,d in planes:
            w=n.rotateBy(inverse)
            test.append((w,d+shoulder*(w-n)))
        return not _penetration(points,test,-.45*unit)
    limit=math.radians(30.)
    low=0.
    for step in range(1,7):
        high=limit*step/6
        if clear(high):
            for _ in range(6):
                mid=(low+high)/2
                if clear(mid):
                    high=mid
                else:
                    low=mid
            return axis,high
        low=high
    return None,0.


def _blend_axis(axes, amounts, i, radius, om):
    value=om.MVector()
    for j in range(max(0,i-radius*4),min(len(axes),i+radius*4+1)):
        if axes[j] is not None and amounts[j]>0:
            value+=axes[j]*(amounts[j]*math.exp(-2.*((j-i)/radius)**2))
    return value.normal() if value.length()>1.e-10 else om.MVector()


def prepare(row, blocked, floor, unit, normals, om):
    """Keep per-frame measurements, not a second copy of every skinned mesh."""
    h=row['shoulder']
    points=row['hand']
    outward=(h-row['other']).normal()
    axis,turn=None,0.
    plane=outward
    lift=0.
    if points and not blocked:
        path=_center(points,om)-h
        path.y=0.
        plane=path.normal()+outward*.70
        plane.y=0.
        plane=plane.normal()
        axis,turn=face_turn(points,row.get('head'),h,row['elbow'],outward,unit,normals,om)
        lift=floor_turn(points,h,plane,floor,.45*unit,unit)
    row['candidate']=bool(points)
    row['head']=None
    row['hand']=[p for p in points if p.y<floor+.45*unit] if lift else []
    row['request']=(axis,turn,plane,lift)


def plan(rows, blocked, fps, floor, unit, check=None):
    """Smooth the two corrections separately. The floor takes priority."""
    import maya.api.OpenMaya as om
    up=om.MVector(0.,1.,0.)
    normals=directions(om)
    floor_axes=[]
    face_axes=[]
    lifts=[]
    turns=[]
    for i,r in enumerate(rows):
        if check:
            check()
        if 'request' not in r:
            prepare(r,blocked[i],floor,unit,normals,om)
        axis,turn,plane,lift=r['request']
        face_axes.append(axis)
        turns.append(turn)
        floor_axes.append(plane^up)
        lifts.append(lift)
    radius=max(2,min(12,round(fps*.14)))
    angles=envelope(turns,blocked,fps)
    axes=[]
    for i,r in enumerate(rows):
        floor_axis=_blend_axis(floor_axes,lifts,i,radius,om)
        face_axis=_blend_axis(face_axes,turns,i,radius,om)
        axes.append((floor_axis,face_axis))
    minima=[floor_turn(r['hand'],r['shoulder'],up^axes[i][0],floor,.45*unit,unit) if lifts[i] else 0.
            for i,r in enumerate(rows)]
    rises=envelope(minima,blocked,fps)
    changes=[]
    for i,(lift,turn) in enumerate(zip(rises,angles)):
        a,b=axes[i]
        if lift>=math.radians(.025) and a.length()>.9:
            changes.append(('floor',a,lift))
        elif turn>=math.radians(.025) and b.length()>.9:
            changes.append(('head',b,turn))
        else:
            changes.append(None)
    return changes
