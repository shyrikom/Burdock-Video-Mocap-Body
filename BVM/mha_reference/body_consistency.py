"""Confidence-gated body corrections before resampling independent FK targets."""
import math
from statistics import median
from .pose_consistency import smooth


def _curve(values, fps):
    """Filter the correction only. Missing evidence releases it smoothly."""
    width=max(1,round(fps*.075))
    return [sum(values[j]*(width+1-abs(i-j))
                for j in range(max(0,i-width),min(len(values),i+width+1)))/(width+1)**2
            for i in range(len(values))]


def _roll(a,b,predicted,span,limit):
    """Image-plane roll, excluding edge-on views and swapped sides."""
    if min(a[2],b[2])<.78:return 0.
    x,y=a[0]-b[0],b[1]-a[1]
    u,v=predicted
    if x*u<=0 or min(abs(x)/max(1.,span),abs(u))<.57:return 0.
    error=math.atan2(u*y-v*x,u*x+v*y)
    amp=abs(error)
    w=smooth((amp-.06)/.19)*smooth((.77-amp)/.31)
    return max(-limit,min(limit,error*.55))*w


def upper(data, observations, camera):
    """Use shoulders and ears for bank. Leave yaw and independent looks free."""
    import maya.api.OpenMaya as om
    names=data['names']
    ids={k:i for i,k in enumerate(names)}
    parts=('Hips','Spine1','Spine2','Chest','Neck1','Neck2','Head')
    if not all(k in ids for k in parts+('LeftLeg','RightLeg')):return {}
    if not isinstance(camera,(tuple,list)) or len(camera)!=3 or any(
            not isinstance(r,(tuple,list)) or len(r)!=3 or
            not all(type(x) in (int,float) and math.isfinite(x) and abs(x)<=1.001 for x in r)
            for r in camera):return {}
    world,rest=data['world'],data['neutral']
    fps=data['fps']
    if len(world)<max(5,.24*fps):return {}
    left=om.MVector(*rest[ids['LeftLeg']][12:15])-om.MVector(*rest[ids['RightLeg']][12:15])
    left.y=0.
    if left.length()<1.e-5:return {}
    left.normalize()
    X,Y,Z=[om.MVector(*(camera[i][k] for i in range(3))).normal() for k in range(3)]
    up=om.MVector(0,1,0)
    if abs(Z.y)>.55 or abs((X^Y)*Z)<.99:return {}
    inverse={k:om.MMatrix(rest[ids[k]]).inverse() for k in parts}
    if observations:
        widths=[sorted(math.dist(row[i][:2],row[i+1][:2]) for row in observations)[int(.85*len(world))]
                for i in (0,2)]
    bends=[];chest=[];head=[];axes=[];upright=[]
    for i,row in enumerate(world):
        def orient(k):return inverse[k]*om.MMatrix(row[ids[k]])
        h,c,g=map(orient,('Hips','Chest','Head'))
        base,body,look=up*h,up*c,up*g
        axis=left*c
        axes.append(axis)
        w=smooth((base*up-.34)/.41)*smooth((body*up-.02)/.39)*smooth((look*up-.4)/.43)
        upright.append(w)
        # Excessive opposing flexion on landing produces a kink at the neck.
        # Share just the excess with the upper spine, preserving the head lead.
        flex=math.atan2((base^body)*axis,base*body)
        neck=math.atan2((body^look)*axis,body*look)
        over=min(max(0.,abs(flex)-.55),max(0.,abs(neck)-.68))
        bends.append(-math.copysign(min(.21,over*.48),flex)*w if flex*neck<0. else 0.)
        def bank(k,vec,cap):
            if not observations or widths[k]<8:return 0.
            a,b=observations[i][2*k:2*k+2]
            return _roll(a,b,(vec*X,vec*Y),widths[k],cap)*w*smooth((.55-abs(Z.y))/.24)
        chest.append(bank(1,axis,.15))
        head.append(bank(0,left*g,.18))
    changed=0
    for i,(flex,roll,tilt) in enumerate(zip(*(_curve(v,fps) for v in (bends,chest,head)))):
        active=max(abs(flex),abs(roll),abs(tilt))>=.001
        if not active and not upright[i]:continue
        row=world[i]
        for k,p,r,t in (('Spine1',.25,.25,0.),('Spine2',.64,.65,0.),('Chest',1.,1.,0.),
                        ('Neck1',.70,.65,.32),('Neck2',.43,.3,.66),('Head',.22,0.,1.)):
            m=row[ids[k]]
            turn=om.MQuaternion(flex*p,axes[i]).asMatrix()*om.MQuaternion(roll*r+tilt*t,Z).asMatrix()
            m[:12]=list(om.MMatrix(m)*turn)[:12]
        # A bank correction must not force a head already turned over one
        # shoulder farther away from the chest. Share excess with the neck.
        to_chest=(inverse['Head']*om.MMatrix(row[ids['Head']])).inverse()*inverse['Chest']*om.MMatrix(row[ids['Chest']])
        q=om.MTransformationMatrix(to_chest).rotation(asQuaternion=True)
        angle=2*math.acos(min(1.,abs(q.w)))
        if angle>1.10 and angle<2.4:
            correction=upright[i]*.62*(angle-1.10)*smooth((angle-1.10)/.19)*smooth((2.4-angle)/.65)
            for k,w in (('Neck1',.27),('Neck2',.61),('Head',1.)):
                m=row[ids[k]]
                correction_q=om.MQuaternion.slerp(om.MQuaternion(),q,w*correction/angle)
                m[:12]=list(om.MMatrix(m)*correction_q.asMatrix())[:12]
            active=active or correction>.001
        changed+=int(active)
    return dict(samples=changed) if changed else {}


def _runs(values,fps,arm=False):
    """Bound support in time. Never freeze or mirror a long hidden limb."""
    i=0
    while i<len(values):
        if values[i]>=.55:
            i+=1
            continue
        a=i
        while i<len(values) and values[i]<.55:i+=1
        if min(values[a:i])>=.38:continue
        if arm:
            lo,hi=max(a,1),min(i,len(values)-1)
            if hi>lo:yield lo,hi
        elif a and i<len(values) and i-a<=.46*fps:
            yield a,i


def _ease(local,a,b,strength,om):
    """Diffuse changes in angular velocity only inside a low-confidence gap."""
    turns={i:om.MTransformationMatrix(m).rotation(asQuaternion=True) for i,m in local.items()}
    def distance(u,v):
        return 2*math.acos(min(1.,abs(u.x*v.x+u.y*v.y+u.z*v.z+u.w*v.w)))
    def cost(track):
        costs=[distance(track[i],om.MQuaternion.slerp(track[i-1],track[i+1],.5))
               for i in range(a-1,b+1) if i-1 in track and i+1 in track]
        return max(costs),sum(x*x for x in costs)
    peak,energy=cost(turns)
    current=dict(turns)
    accepted={}
    for _ in range(5):
        updated=dict(current)
        # Gradient of the squared second differences in rotation space.
        # Neighbours contribute too, so a fix cannot simply push the kink
        # onto the first visible frame after the occlusion.
        residual={}
        for i in range(a-1,b+1):
            if i-1 not in current or i+1 not in current:continue
            mid=om.MQuaternion.slerp(current[i-1],current[i+1],.5)
            q=current[i].inverse()*mid
            residual[i]=om.MVector(q.x,q.y,q.z)*math.copysign(2.,q.w)
        for i in range(a,b):
            change=(residual[i]*2-residual.get(i-1,om.MVector())-residual.get(i+1,om.MVector()))
            step=change.length()*.18*strength[i]
            if step<1.e-8:continue
            target=current[i]*om.MQuaternion(step,change.normal())
            amount=distance(turns[i],target)
            updated[i]=om.MQuaternion.slerp(turns[i],target,min(1.,.14/max(amount,1.e-8)))
        current=updated
        p,e=cost(current)
        if p<=peak+1.e-5 and e<energy:
            accepted={i:turns[i].asMatrix().inverse()*current[i].asMatrix() for i in range(a,b)}
            energy=e
    return accepted


def _knees(original, a,b,weights,om):
    """Minimize world-space knee acceleration on a fixed hip/ankle arc."""
    axes={}
    points={i:row[1] for i,row in original.items()}
    for i in range(a,b):
        h,k,e=original[i]
        axis=(e-h).normal()
        radius=((k-h)^axis).length()
        if axis.length()>.99 and radius>.055*((k-h).length()+(e-k).length()):
            axes[i]=axis
    if not axes:return {}
    def curvature(p):
        return {i:(p[i-1]-p[i])+(p[i+1]-p[i]) for i in p if i-1 in p and i+1 in p}
    def score(c):
        energy=[v*v for v in c.values()]
        return max(energy),sum(energy)
    c=curvature(points)
    peak,total=score(c)
    angles={i:0. for i in axes}
    accepted={}
    for _ in range(6):
        for i,axis in axes.items():
            h,k,e=original[i]
            tangent=axis^(points[i]-h)
            gradient=c.get(i-1,om.MVector())-c[i]*2+c.get(i+1,om.MVector())
            step=-.095*weights[i]*(gradient*tangent)/(tangent*tangent)
            angles[i]=max(-.14,min(.14,angles[i]+step))
            turn=om.MQuaternion(angles[i],axis)
            points[i]=h+(k-h).rotateBy(turn)
        c=curvature(points)
        p,e=score(c)
        if p<=peak and e<total:
            accepted={i:om.MQuaternion(v,axes[i]).asMatrix() for i,v in angles.items()}
            total=e
    return accepted


def limbs(data, samples):
    """Adjust hidden arm rotations and knee planes. Keep foot endpoints fixed."""
    if not samples:return {}
    import maya.api.OpenMaya as om
    ids={k:i for i,k in enumerate(data['names'])}
    world,states,fps=data['world'],data['states'],data['fps']
    width=max(2,round(.10*fps))
    result={}
    for s,prefix in enumerate(('Left','Right')):
        for leg in (False,True):
            root='Hips' if leg else 'Chest'
            keys=[prefix+k for k in (('Leg','Shin','Foot') if leg else ('Arm','ForeArm','Hand'))]
            if not all(k in ids for k in keys+[root]):continue
            confidence=[row[s+(6 if leg else 2)][2] for row in samples]
            count=0
            for a,b in _runs(confidence,fps,not leg):
                if leg and (not states or any(row[s]!=0 for row in states[a-1:b+1])):continue
                original={j:[om.MVector(*world[j][ids[name]][12:15]) for name in keys]
                          for j in range(max(0,a-width),min(len(world),b+width))}
                def pos(i,k):return original[i][k]
                def rot(i,k):return om.MMatrix(world[i][ids[k]])
                if leg:
                    weights={i:smooth((.58-confidence[i])/.34) for i in range(a,b)}
                    turns=_knees(original,a,b,weights,om)
                else:
                    turns=[]
                    for j,key in enumerate(keys):
                        weights={i:smooth((.58-confidence[i])/.34) for i in range(a,b)}
                        if j==0:
                            weights={i:w*smooth((.60-samples[i][s][2])/.34) for i,w in weights.items()}
                        turns.append(_ease({t:rot(t,key) for t in original},a,b,weights,om))
                for i in range(a,b):
                    row=world[i]
                    h,k,e=[pos(i,j) for j in range(3)]
                    if leg:
                        # Resolve an unstable knee plane by swivelling around
                        # hip-to-ankle. Both endpoints and leg lengths are exact.
                        if i not in turns:continue
                        turn=turns[i]
                        for key in keys[:2]:
                            row[ids[key]][:12]=list(rot(i,key)*turn)[:12]
                        row[ids[keys[1]]][12:15]=list(h+(k-h)*turn)
                    else:
                        if not any(turns):continue
                        offset=om.MVector()
                        for j,key in enumerate(keys):
                            old=rot(i,key)
                            rotator=turns[j].get(i,om.MMatrix())
                            previous=(h,k,e)[j]
                            updated=list(old*rotator)
                            updated[12:15]=list(previous+offset)
                            row[ids[key]]=updated
                            if j<2:
                                delta=(k,e)[j]-previous
                                offset+=delta*rotator-delta
                            else:
                                change=old.inverse()*om.MMatrix(updated)
                                for name,index in ids.items():
                                    if name.startswith(key) and name!=key:
                                        row[index]=list(om.MMatrix(row[index])*change)
                    count+=1
            if count:result[keys[1]]=count
    return result
