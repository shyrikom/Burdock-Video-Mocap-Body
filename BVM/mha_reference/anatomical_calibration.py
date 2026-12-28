"""Calibrate anatomical directions, not the vendor rig's relaxed finger pose."""
import math


def correct(source_pose,target_pose,source,target,rest,names,convert):
    import maya.api.OpenMaya as om
    tp=target_pose['transforms'];sp=source_pose['transforms'];te=target['entries'];se=source['entries']
    def target_matrix(role):return om.MMatrix(tp[te[role]['source']]['matrix'])
    def source_matrix(name):return convert(om.MMatrix(rest[names.index(name)]))
    def point(matrix):return om.MVector(*list(matrix)[12:15])
    def frame(direction,across):
        x=direction.normal();y=across-x*(across*x)
        if y.length()<1e-6:return None
        y.normalize();z=x^y
        return om.MMatrix([x.x,x.y,x.z,0,y.x,y.y,y.z,0,z.x,z.y,z.z,0,0,0,0,1])
    applied=[]
    def adjust(role,sdir,tdir,sacross=None,tacross=None):
        if role not in se or min(sdir.length(),tdir.length())<1e-7:return
        if sacross is None:correction=om.MQuaternion(sdir.normal(),tdir.normal()).asMatrix()
        else:
            a,b=frame(sdir,sacross),frame(tdir,tacross)
            if a is None or b is None:return
            correction=a.inverse()*b
        node=se[role]['source'];m=om.MTransformationMatrix(om.MMatrix(sp[node]['matrix']));old=point(m.asMatrix());m.setTranslation(om.MVector(),om.MSpace.kTransform)
        m=om.MTransformationMatrix(m.asMatrix()*correction);m.setTranslation(old,om.MSpace.kTransform);angles=m.rotation(asQuaternion=True).asEulerRotation()
        # Source snapshots use cmds.xform angle units; match the scene setting.
        import maya.cmds as c
        factor=180/math.pi if c.currentUnit(q=True,angle=True)=='deg' else 1.
        sp[node]['matrix']=list(m.asMatrix());sp[node]['rotation']=[a*factor for a in (angles.x,angles.y,angles.z)];applied.append(role)
    for side,prefix in (('l','Left'),('r','Right')):
        for role,child,sname,schild in [('upperarm','lowerarm','Arm','ForeArm'),('lowerarm','hand','ForeArm','Hand'),('thigh','calf','Leg','Shin'),('calf','foot','Shin','Foot'),('foot','ball','Foot','ToeBase')]:
            a,b=role+'.'+side,child+'.'+side
            if a in te and b in te:adjust(a,point(source_matrix(prefix+schild))-point(source_matrix(prefix+sname)),point(target_matrix(b))-point(target_matrix(a)))
        hand='hand.'+side;mid='middle1.'+side;index='index1.'+side;pinky='pinky1.'+side
        if hand not in se or not all(x in te for x in (hand,mid,index,pinky)):continue
        sw=point(source_matrix(prefix+'Hand'));tw=point(target_matrix(hand));sa=point(source_matrix(prefix+'HandIndex2'))-point(source_matrix(prefix+'HandPinky2'));ta=point(target_matrix(index))-point(target_matrix(pinky))
        adjust(hand,point(source_matrix(prefix+'HandMiddle2'))-sw,point(target_matrix(mid))-tw,sa,ta)
        for digit in ('index','middle','ring','pinky','thumb'):
            met=digit+'_metacarpal.'+side
            if met in se:
                adjust(met,point(source_matrix(prefix+'Hand'+digit.title()+'2'))-point(source_matrix(prefix+'Hand'+digit.title()+'1')),point(target_matrix(digit+'1.'+side))-point(target_matrix(met)),sa,ta)
            for k in (1,2,3):
                role=digit+str(k)+'.'+side
                if role not in se:continue
                name=prefix+'Hand'+digit.title()+str(k if digit=='thumb' else k+1)
                child=prefix+'Hand'+digit.title()+('End' if k==3 else str(k+1 if digit=='thumb' else k+2))
                sdir=point(source_matrix(child))-point(source_matrix(name))
                if k<3 and digit+str(k+1)+'.'+side in te:tdir=point(target_matrix(digit+str(k+1)+'.'+side))-point(target_matrix(role))
                else:
                    # Terminal phalanx has no endpoint in many production rigs.
                    # Transport the preceding bone's local aim through its own
                    # joint frame, rather than assuming a world X/Y axis.
                    parent=digit+'2.'+side
                    if parent not in te:continue
                    pm=target_matrix(parent);cm=target_matrix(role);tdir=(point(cm)-point(pm))*pm.inverse()*cm
                adjust(role,sdir,tdir,sa,ta)
    return dict(method='Bone directions and palm basis; terminal phalanx uses inherited local aim',roles=applied)
