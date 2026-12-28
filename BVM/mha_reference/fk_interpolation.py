"""Keep rotations continuous on a newly generated FK layer near a supported hand.

The same shoulder orientation has more than one Euler representation. Picking
the one nearest to the input independently at each key can leave a large swing
between two correct poses. Follow the preceding solved pose and add samples
only where channel interpolation departs from the short rotation arc.
"""
import math


def _arc(om, tick, t, a, u, b, depth=0):
    b = b.closestSolution(a)
    if depth < 5 and u-t > 4*tick and max(abs(x-y) for x,y in zip(a,b)) > math.radians(10):
        mid = round((t+u)/2/tick)*tick
        ratio = (mid-t)/(u-t)
        q = om.MQuaternion.slerp(a.asQuaternion(), b.asQuaternion(), ratio)
        linear = om.MEulerRotation(*(x+(y-x)*ratio for x,y in zip(a,b)), a.order)
        # Quaternion dot product is the cosine of half the physical angle.
        if abs(sum(x*y for x,y in zip(linear.asQuaternion(), q))) < math.cos(math.radians(.2)):
            m = q.asEulerRotation()
            m.reorderIt(a.order)
            left = _arc(om,tick,t,a,mid,m,depth+1)
            return left + _arc(om,tick,mid,left[-1][1],u,b,depth+1)
    return [(u,b)]


def _tail_transform(original, chosen, order, tolerance=1.e-6):
    """One affine change of Euler coordinates, valid for every angle on the tail.

    With a Tait-Bryan rotation, the alternate representation reflects its
    middle component and adds half a turn to the other two. Applying this
    same transform to the following curves preserves the original rotation
    at fractional times too. Only accept exact equivalent branches.
    """
    if not isinstance(order, int) or not 0 <= order < 6:
        raise ValueError('Неизвестный порядок вращения.')
    offset = [b-a for a,b in zip(original,chosen)]
    turn = 2*math.pi
    if all(abs(math.remainder(d,turn)) <= tolerance for d in offset):
        return [(1,round(d/turn)*turn) for d in offset]
    middle = (1,2,0,2,0,1)[order]  # XYZ, YZX, ZXY, XZY, YXZ, ZYX
    mapping = []
    for index,(a,b) in enumerate(zip(original,chosen)):
        scale = -1 if index==middle else 1
        multiple = round((b-scale*a)/math.pi)
        if multiple%2!=1 or abs(b-(scale*a+multiple*math.pi))>tolerance:
            raise ValueError('Поворот после опоры не удалось сохранить.')
        mapping.append((scale,multiple*math.pi))
    return mapping


def _follow(c, group, original, selected, order, radians, times):
    for curve,(scale,offset) in zip(group,_tail_transform(original,selected,order)):
        if scale<0:
            # Reflect the tangents along with their values. This operates on
            # the new capture layer only. No key changes time.
            c.scaleKey(curve, time=times, valueScale=-1., valuePivot=offset/(2.*radians))
        elif offset:
            c.keyframe(curve, edit=True, relative=True, time=times, valueChange=offset/radians)


def align(controls, curves, window, fps, tick, radians, check):
    """Operate only on the new layer's own three rotation curves per control."""
    import maya.cmds as c
    import maya.api.OpenMaya as om

    pad = .13*fps
    for i,control in enumerate(controls):
        check()
        group = curves[3*i:3*i+3]
        order = c.getAttr(control+'.rotateOrder')
        times = c.keyframe(group[0],q=True,tc=True)
        if not times or any(c.keyframe(n,q=True,tc=True) != times for n in group[1:]):
            raise ValueError('Ключи вращения расположены на разных кадрах.')
        xyz = [c.keyframe(n,q=True,vc=True) for n in group]
        prev = None
        branch = None
        for index,(t,x,y,z) in enumerate(zip(times,*xyz)):
            if index%48 == 0:
                check()
            value = om.MEulerRotation(x*radians,y*radians,z*radians,order)
            if prev is None or t < window[0]-pad:
                prev = t,value
                continue
            if t > window[-1]+pad:
                if branch:
                    _follow(c, group, *branch, order, radians, (t,times[-1]))
                break
            path = _arc(om,tick,*prev,t,value)
            for mid,angle in path[:-1]:
                for n,val in zip(group,angle):
                    c.setKeyframe(n,time=mid,value=val/radians,
                                  inTangentType='linear',outTangentType='linear')
            prev = path[-1]
            branch = tuple(value), tuple(prev[1])
            offset = [a-b for a,b in zip(prev[1],value)]
            for n,v,a in zip(group,offset,prev[1]):
                if abs(v)>1.e-6:
                    c.keyframe(n,edit=True,absolute=True,time=(t,t),valueChange=a/radians)
