"""Two-bone goals that retain the captured knee plane and joint twist.

A foot transform alone leaves a leg's swivel unconstrained. Build the full
chain target before the numerical rig solve, using the unedited pose as prior.
"""
import math


def targets(limb, foot_goal, reference, swivel=0., knee_goal=None, toe_guide=None, hop_guide=None, stance=None):
    import maya.cmds as c
    import maya.api.OpenMaya as om

    def position(m):
        return om.MVector(*list(m)[12:15])

    def frame(direction, normal):
        x=direction.normal();y=(normal-x*(normal*x)).normal();z=x^y
        return om.MMatrix([x.x,x.y,x.z,0,y.x,y.y,y.z,0,z.x,z.y,z.z,0,0,0,0,1])

    old_h,old_k,old_a,old_point=[om.MMatrix(m) for m in reference]
    h0,k0,a0=[position(m) for m in (old_h,old_k,old_a)]
    h=om.MVector(*c.xform(limb['joints'][0],q=True,ws=True,t=True))
    ankle=om.MPoint(a0.x,a0.y,a0.z)*old_point.inverse()*om.MMatrix(foot_goal)
    a=om.MVector(ankle.x,ankle.y,ankle.z)
    u,v=k0-h0,a0-k0;l1,l2=u.length(),v.length();axis0=(a0-h0).normal()
    pole=u-axis0*(u*axis0)
    if pole.length()<1e-8:
        raise ValueError('Нельзя определить плоскость полностью прямого колена.')
    axis=(a-h).normal();dist=(a-h).length()
    if dist>l1+l2+1e-4 or dist<abs(l1-l2)-1e-4:
        raise ValueError('Опорная стопа недостижима без изменения длины ноги.')
    pole=pole.rotateBy(om.MQuaternion(axis0,axis)).normal()
    if stance:
        front,weight=stance
        normal=om.MVector(*front).normal()^om.MVector(0.,1.,0.)
        toward=normal^axis
        if toward.length()>.7 and pole*toward>0.:
            pole=(pole*(1.-weight)+toward.normal()*weight).normal()
    if toe_guide is not None:
        from .pose_consistency import supported_swivel
        ball,weight=toe_guide
        toe=om.MPoint(*ball[12:15])*old_point.inverse()*om.MMatrix(foot_goal)
        forward=om.MVector(toe.x-a.x,0.,toe.z-a.z)
        if forward.length()>.05*(l1+l2):
            swivel+=supported_swivel(pole,axis,forward.normal(),weight,u.angle(v))
    if knee_goal is not None:
        toward=om.MVector(*knee_goal)-h
        projected=toward-axis*(toward*axis)
        if projected.length()<1.e-8 or projected*pole<=0.:
            raise ValueError('Не удаётся удержать направление колена.')
        pole=projected.normal()
    if swivel:
        pole=pole.rotateBy(om.MQuaternion(swivel,axis))
    along=(l1*l1-l2*l2+dist*dist)/(2*max(dist,1e-10))
    radius=math.sqrt(max(0.,l1*l1-along*along))
    if hop_guide:
        from .leg_clearance import hop_pole
        pole=hop_pole(pole,axis,h+axis*along,radius,hop_guide)
    k=h+axis*along+pole*radius
    normal0=(u^v).normal();normal=((k-h)^(a-k)).normal()
    # At extension use the transported plane, without changing its hemisphere.
    if normal.length()<1e-8:normal=normal0.rotateBy(om.MQuaternion(axis0,axis))
    desired={}
    for node,old,d0,d1,p in ((limb['joints'][0],old_h,u,k-h,h),(limb['joints'][1],old_k,v,a-k,k)):
        transform=om.MTransformationMatrix(old)
        transform.setTranslation(om.MVector(),om.MSpace.kTransform)
        transform=om.MTransformationMatrix(transform.asMatrix()*frame(d0,normal0).inverse()*frame(d1,normal))
        transform.setTranslation(p,om.MSpace.kTransform);desired[node]=list(transform.asMatrix())
    desired[limb['point']]=foot_goal
    return desired
