"""Refine visible thumb flexion and damp wrist-space noise in Body motion."""
import math

from .pose_consistency import smooth


def thumb(row, ids, hand, weight, values, om):
    """Correct the two thumb hinges, retaining the captured base opposition."""
    keys = [ids[hand+'Thumb'+part] for part in ('1','2','3','End')]
    def point(i):
        return om.MVector(*row[keys[i]][12:15])
    for i in (1,2):
        a,b,c = point(i-1),point(i),point(i+1)
        u,v = (b-a).normal(),(c-b).normal()
        normal = u ^ v
        # Near extension the bend plane is not identifiable. Never choose
        # its sign from the camera, which would invert the far hand.
        if normal.length() < .035 or u*v < -.25:
            continue
        angle = math.atan2(normal.length(),u*v)
        measured = math.radians(min(values[i], 65. if i==1 else 78.))
        change = .27 * math.tanh((measured-angle)/.27)
        change *= .76 * weight * smooth((angle-.035)/.17)
        rotation = om.MQuaternion(change,normal.normal()).asMatrix()
        for j in range(i,4):
            m=row[keys[j]]
            pos=point(j)
            m[:12]=list(om.MMatrix(m)*rotation)[:12]
            m[12:15]=list(b+(pos-b)*rotation)


def _deltas(rotations, width, cap, om):
    """Time-symmetric quaternion residual. Keep endpoints and constant turns."""
    curve=[om.MTransformationMatrix(m).rotation(asQuaternion=True) for m in rotations]
    for i,q in enumerate(curve):
        count=min(width,i,len(curve)-1-i)
        correction=om.MVector()
        mass=width+1.
        for step in range(1,count+1):
            w=width+1-step
            relative=q.inverse()*om.MQuaternion.slerp(curve[i-step],curve[i+step],.5)
            correction+=om.MVector(relative.x,relative.y,relative.z)*math.copysign(4.*w,relative.w)
            mass+=2.*w
        correction/=mass
        length=correction.length()
        if length<1.e-7:
            yield None
        else:
            yield om.MQuaternion(cap*math.tanh(length/cap),correction/length).asMatrix()


def stabilize(data, ids, hand, mode, signals, om):
    """Filter orientation in parent space. Keep wrist positions and grip intact."""
    frames=data['world']
    arm=ids.get(hand.replace('Hand','ForeArm'))
    wrist=ids[hand]
    if len(frames)<5 or arm is None or (mode=='auto' and not signals):
        return
    width=max(1,round(.091*data['fps']))
    digits=[j for name,j in ids.items() if name.startswith(hand) and j!=wrist]
    parents=[om.MMatrix(row[arm]) for row in frames]
    relative=[om.MMatrix(row[wrist])*base.inverse() for row,base in zip(frames,parents)]
    for i,delta in enumerate(_deltas(relative,width,.095,om)):
        if delta is None:
            continue
        # Use the body wrist for this correction. Finger detection gaps
        # must not cause the wrist filter to switch off mid-turn.
        row=frames[i]
        rotation=parents[i].inverse()*delta*parents[i]
        pivot=om.MVector(*row[wrist][12:15])
        for index in [wrist]+digits:
            m=row[index]
            pos=om.MVector(*m[12:15])
            m[:12]=list(om.MMatrix(m)*rotation)[:12]
            if index!=wrist:
                m[12:15]=list(pivot+(pos-pivot)*rotation)
    if mode!='auto':
        return
    # Smooth each segment in the palm frame. Propagate lengths down the
    # chain after each joint, preserving motion of the wrist and its roll.
    bases=[om.MMatrix(row[wrist]) for row in frames]
    inv=[m.inverse() for m in bases]
    for digit in ('Thumb','Index','Middle','Ring','Pinky'):
        start=1 if digit=='Thumb' else 2
        keys=[ids[hand+digit+str(j)] for j in range(start,start+3)]+[ids[hand+digit+'End']]
        for j,index in enumerate(keys[:-1]):
            relative=[om.MMatrix(row[index])*base for row,base in zip(frames,inv)]
            for i,delta in enumerate(_deltas(relative,width,.14,om)):
                if delta is None or i not in signals:
                    continue
                w=signals[i][0]
                q=om.MTransformationMatrix(delta).rotation(asQuaternion=True)
                rotation=inv[i]*om.MQuaternion.slerp(om.MQuaternion(),q,w).asMatrix()*bases[i]
                row=frames[i]
                m=row[index]
                m[:12]=list(om.MMatrix(m)*rotation)[:12]
                pivot=om.MVector(*m[12:15])
                child=om.MVector(*row[keys[j+1]][12:15])
                shift=(child-pivot)*rotation-(child-pivot)
                for sub in keys[j+1:]:
                    row[sub][12:15]=list(om.MVector(*row[sub][12:15])+shift)
