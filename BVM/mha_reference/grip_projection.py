"""Use visible wrist and elbow observations to guide a hand holding a prop.

The two-dimensional target is a displacement from the observed shoulder,
not an absolute pixel. Moving the whole arm around the shoulder preserves
the existing elbow bend, wrist roll and finger pose even on a different rig.
"""
import math

from .pose_consistency import smooth


def _dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _diff(a,b):
    return tuple(x-y for x,y in zip(a,b))


def _size(v):
    return math.sqrt(_dot(v,v))


def _finite(v):
    return (isinstance(v,(tuple,list)) and len(v)==3
            and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<1.e8 for x in v))


def _camera(item):
    if not isinstance(item,dict):
        return None
    r, center = item.get('rotation'),item.get('position')
    if (not _finite(center) or not isinstance(r,(tuple,list)) or len(r)!=3
            or not all(_finite(v) and abs(_dot(v,v)-1.)<.01 for v in r)
            or _dot(_cross(r[0],r[1]),r[2])<.99):
        return None
    x,y,z = zip(*r)
    return center,x,tuple(-v for v in y),z


def _step(points, observed, rival, camera, focal):
    """A damped least-squares shoulder swing, in radians, around world axes."""
    shoulder, elbow, wrist = points
    a,b,c = observed
    confidence = min(a[2],b[2],c[2])
    if confidence<=.65:
        return None
    center,x,y,z = camera
    def project(point):
        p = _diff(point,center)
        depth = -_dot(p,z)
        if depth<=1.e-4:
            return None
        return (_dot(p,x)/depth,_dot(p,y)/depth,depth)
    base,middle,end = map(project,points)
    if not base or not middle or not end:
        return None
    length = math.dist(elbow,shoulder)+math.dist(wrist,elbow)
    span = length*focal/base[2]
    reach = _diff(wrist,shoulder)
    if span<24. or _size(reach)<.21*length:
        return None
    if rival[2]>.5 and math.dist(rival[:2],c[:2])<.12*span:
        return None
    def residual(joint,point):
        return tuple(point[k]-a[k]-focal*(joint[k]-base[k]) for k in (0,1))
    wr,el = residual(end,c),residual(middle,b)
    err = _size(wr)/span
    # A confident but implausible jump is usually a side swap. Do not
    # chase subpixel changes or correct an uncertain shoulder either.
    if err>.37 or _size(el)>.30*span:
        return None
    # d(project(R * reach))/d(rotation vector), including perspective.
    def jacobian(ray,pt):
        return [_cross(ray,tuple((u+pt[i]*v)*focal/pt[2] for u,v in zip(axis,z)))
                for i,axis in enumerate((x,y))]
    jx,jy = jacobian(reach,end)
    damping = (.24*span)**2
    xx,xy,yy = _dot(jx,jx)+damping,_dot(jx,jy),_dot(jy,jy)+damping
    det = xx*yy-xy*xy
    dx,dy = (yy*wr[0]-xy*wr[1])/det,(xx*wr[1]-xy*wr[0])/det
    delta = tuple(dx*r+dy*s for r,s in zip(jx,jy))
    # Limit the displacement of a correctly observed elbow.
    ex,ey = jacobian(_diff(elbow,shoulder),middle)
    gain = smooth((confidence-.65)/.25)*smooth((.37-err)/.10)*smooth((err-.025)/.06)
    gain *= .81 * min(1.,.22/max(_size(delta),1.e-8))
    shift = _dot(ex,delta)*gain,_dot(ey,delta)*gain
    expense = _size(_diff(el,shift))-_size(el)
    if expense>.03*span:
        gain *= .03*span/expense
    return tuple(d*gain for d in delta)


def _stable(steps, fps):
    """Use adjacent evidence and smoothly release at a change in visibility."""
    width = max(2,round(.113*fps))
    for i, step in enumerate(steps):
        # An isolated observation cannot change the animation. Low confidence
        # frames contribute zero and receive no extrapolated prop target.
        if not step:
            yield None
            continue
        window, mass, seen = [], 0., 0
        distance = width+1
        for j in range(max(0,i-width),min(len(steps),i+width+1)):
            weight = width+1-abs(j-i)
            mass += weight
            if steps[j]:
                window.append((weight,steps[j]))
                if _dot(steps[j],steps[j])>.001**2:
                    seen += 1
            else:
                distance = min(distance,abs(i-j))
        if seen<2:
            yield None
            continue
        fade = smooth(distance/(1.+.095*fps))
        avg = tuple(fade*sum(w*v[k] for w,v in window)/mass for k in (0,1,2))
        yield avg if _size(avg)>.0002 else None


def guide(data,meta,upper,modes):
    """Guide a single held hand. Contact, coupled holds and poses are excluded."""
    from .body_hands import MODES
    sides = [s for s,m in enumerate(modes) if m in MODES and m not in ('auto','source')]
    if (len(sides)!=1 or len(modes)!=2 or data.get('recovered_hold')
            or any(meta.get(k) for k in ('palm_contacts','fingertip_contacts','knee_contacts'))):
        return {}
    side = sides[0]
    observations = data.get('pose_observations')
    count = len(data['world'])
    if not upper or not observations or len(observations)!=count or len(upper)!=count:
        return {}
    cam = meta.get('camera')
    resolution = meta.get('image_size')
    if (not isinstance(cam,dict) or cam.get('orthographic')
            or not isinstance(resolution,(tuple,list)) or len(resolution)!=2
            or not all(type(v) is int and 1<=v<=65536 for v in resolution)
            or type(cam.get('focal_mm')) not in (int,float) or not .1<cam['focal_mm']<2000.):
        return {}
    focal = cam['focal_mm']*resolution[0]/36.
    path = cam.get('path')
    if path is not None and (not isinstance(path,list) or len(path)!=count):
        return {}
    prefix = ('Left','Right')[side]
    ids = {k:i for i,k in enumerate(data['names'])}
    names = [prefix+part for part in ('Arm','ForeArm','Hand')]
    if not all(k in ids for k in names):
        return {}
    chain = [ids[k] for k in names]
    steps = []
    for i,row in enumerate(data['world']):
        camera = _camera(path[i] if path else cam)
        if not camera:
            return {}
        points = [row[j][12:15] for j in chain]
        sample = observations[i]
        seen = upper[i][2+side],sample[side],sample[2+side]
        steps.append(_step(points,seen,sample[3-side],camera,focal))
    import maya.api.OpenMaya as om
    joints = chain[:2] + [idx for k,idx in ids.items() if k.startswith(names[2])]
    applied = 0
    for row,step in zip(data['world'],_stable(steps,data['fps'])):
        if step is None:
            continue
        correction = om.MQuaternion(_size(step),om.MVector(*step).normal()).asMatrix()
        pivot = om.MVector(*row[chain[0]][12:15])
        for index in joints:
            matrix = row[index]
            pos = om.MVector(*matrix[12:15])
            matrix[:12] = list(om.MMatrix(matrix)*correction)[:12]
            if index != chain[0]:
                matrix[12:15] = list(pivot+(pos-pivot)*correction)
        applied += 1
    return dict(side='lr'[side],samples=applied) if applied else {}
