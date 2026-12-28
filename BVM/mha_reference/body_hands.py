"""Finger articulation for body takes, relative to each moving palm."""
import json
import math
from statistics import median
from zipfile import BadZipFile

DIGITS = ('Thumb','Index','Middle','Ring','Pinky')
MODES = ('auto','grip','wide','trigger','source')


def samples(folder, meta):
    """Ignore stale or malformed optional observations. Captures remain portable."""
    from .motion_data import signature
    path = folder/'body_hands.json'
    try:
        if not path.is_file() or path.stat().st_size > 8*1024*1024:
            return []
        doc = json.loads(path.read_text(encoding='utf8'))
        if (not isinstance(doc,dict) or doc.get('schema')!=1 or
                doc.get('capture')!=signature(folder,meta)):
            return []
        frames = set(meta['source_frames'])
        rows = doc['samples']
        if not isinstance(rows,list) or len(rows)>len(frames):
            return []
        previous = -1
        for frame,left,right in rows:
            if type(frame)!=int or frame<=previous or frame not in frames:
                return []
            previous=frame
            for hand in (left,right):
                if hand is not None and (not isinstance(hand,list) or len(hand)!=15 or
                        not all(type(v) in (int,float) and 0<=v<=145 for v in hand)):
                    return []
        return rows
    except (OSError,KeyError,ValueError,TypeError,RecursionError,BadZipFile):
        return []


def filtered(rows, frames, side, fps):
    """Local consensus with no extrapolation across long gaps or swaps."""
    seen = [(r[0],r[1+side]) for r in rows if r[1+side] is not None]
    result = {}
    radius = max(2.,fps*.14)
    start=0
    for i,frame in enumerate(frames):
        while start<len(seen) and seen[start][0]<frame-radius:
            start+=1
        window=[]
        for j in range(start,len(seen)):
            t,values=seen[j]
            if t>frame+radius:break
            window.append((1.-((t-frame)/radius)**2,values))
        if len(window)<2:continue
        # A single confident detection can still be the wrong pose.
        center=[median(v[j] for _,v in window) for j in range(15)]
        inliers=[(w,v) for w,v in window if median(abs(a-b) for a,b in zip(v,center))<24.]
        mass=sum(w for w,_ in inliers)
        if len(inliers)<2 or mass<.35:continue
        values=[sum(w*max(c-18.,min(c+18.,v[j])) for w,v in inliers)/mass
                for j,c in enumerate(center)]
        result[i]=(min(.86,mass*.30),values)
    # Filter the confidence as well as the angles. An abrupt transition
    # back to the body prediction can otherwise snap a curled finger open.
    width=max(1,round(.13*fps))
    blended={}
    for i in range(len(frames)):
        window=[]
        norm=0.
        for j in range(max(0,i-width),min(len(frames),i+width+1)):
            kernel=width+1-abs(j-i)
            norm+=kernel
            if j in result:
                w,v=result[j]
                window.append((w*kernel,v))
        mass=sum(w for w,_ in window)
        if mass>.01*norm:
            blended[i]=(mass/norm,[sum(w*v[k] for w,v in window)/mass for k in range(15)])
    return blended


def handle_angles(mode,digit):
    """Per-joint flexion in degrees. Index clearance for a trigger grip."""
    if mode=='open':
        return (6.,9.,4.)
    if mode=='trigger' and digit=='Index':
        return (19.,25.,10.)
    k=DIGITS.index(digit)-1
    if mode=='wide':
        return (41.+k*3.,61.+k*2.,37.+k)
    return (53.+k*3.,78.+k*2.,50.+k)


def _digits(row,rest,ids,hand,mode,signal,om):
    # Construct directions in the wrist bind frame. Every phalanx gets
    # its own world rotation, including when no metacarpal is mapped.
    def point(name):
        return om.MVector(*rest[ids[hand+name]][12:15])
    def rot(m):
        return om.MMatrix(m)
    def frame(x,y):
        x=x.normal()
        y=(y-x*(x*y)).normal()
        z=x^y
        return om.MMatrix([*x,0.,*y,0.,*z,0.,0.,0.,0.,1.])
    wrist=ids[hand]
    travel=rot(rest[wrist]).inverse()*rot(row[wrist])
    axis=(point('Index2')-point('Pinky2')).normal()
    mid=point('Middle2')-point('')
    normal=(mid^axis).normal()*(1. if hand=='LeftHand' else -1.)
    forward=mid.normal()
    if normal.length()<.99:return
    locked=mode!='auto'
    weight,values=signal or (1.,None)
    for d,digit in enumerate(DIGITS):
        if digit=='Thumb':
            # Oppose the handle from the side, not through the palm.
            if not locked:
                from .hand_articulation import thumb
                thumb(row,ids,hand,weight,values,om)
                continue
            wide=mode=='wide'
            if mode=='open':
                aims=[forward*.74+axis*.67+normal*.16,
                      forward*.86+axis*.47+normal*.29,
                      forward*.94+axis*.26+normal*.21]
            else:
                aims=[forward*.60+axis*.25+normal*(.83 if wide else .70),
                      forward*.82-axis*.64+normal*.42,
                      forward*.42-axis*.96-normal*.12]
        else:
            if locked:
                angles=handle_angles(mode,digit)
            else:
                m,p,t=values[3*d:3*d+3]
                angles=(max(0.,min(72.,m-7.)),min(95.,p),min(65.,.52*t+.28*p))
            aims=[]
            total=0.
            for a in angles:
                total+=math.radians(a)
                aims.append(forward*math.cos(total)+normal*math.sin(total))
        first=1 if digit=='Thumb' else 2
        if digit!='Thumb' and locked:
            idx=ids[hand+digit+'1']
            row[idx]=list(rot(rest[idx])*travel)
        for k,direction in enumerate(aims):
            key=digit+str(k+first)
            child=digit+('End' if k==2 else str(k+first+1))
            old=point(child)-point(key)
            # Thumb flexion has a different hinge. Use the shortest swing
            # from rest, preserving its roll at the base.
            if d==0:
                turn=om.MQuaternion(old.normal(),direction.normal()).asMatrix()
            else:
                turn=frame(old,axis).inverse()*frame(direction,axis)
            idx=ids[hand+key]
            goal=list(rot(rest[idx])*turn*travel)
            if locked:
                row[idx][:12]=goal[:12]
            else:
                from .rig_bridge import _blend
                row[idx][:12]=list(_blend(row[idx],goal,weight))[:12]
            if k==0:
                if locked:
                    row[idx][12:15]=list(om.MPoint(*point(key))*travel)[:3]
            # Keep the rest length even on sparse observations.
            delta=rot(rest[idx]).inverse()*rot(row[idx])
            row[ids[hand+child]][12:15]=list(om.MPoint(*point(child))*delta)[:3]


def mapping_counts(target):
    """Count the three controlled segments of each digit, excluding metacarpals."""
    entries = target['entries']
    return [sum(bool((entries.get(d.lower()+str(i)+'.'+side) or {}).get('target'))
                for d in DIGITS for i in (1,2,3)) for side in 'lr']


def validate_grips(target, modes):
    """Check explicit presets before a potentially long video capture."""
    if not isinstance(modes,(tuple,list)) or len(modes)!=2 or any(mode not in MODES for mode in modes):
        raise ValueError('Неизвестный режим хвата.')
    entries=target['entries']
    counts=mapping_counts(target)
    for suffix,mode,count in zip('lr',modes,counts):
        def mapped(role):
            return bool((entries.get(role+'.'+suffix) or {}).get('target'))
        if mode not in ('auto','source') and (
                count<9 or not all(mapped(d+'1') for d in ('thumb','index','middle'))):
            label='левая' if suffix=='l' else 'правая'
            raise ValueError('Для хвата нужны контролы пальцев. Проверьте профиль персонажа.'+
                             ' Выбрана %s рука.'%label)
    return counts


def apply(data, meta, folder, modes, target):
    if meta.get('mode')!='body':return {}
    import maya.api.OpenMaya as om
    ids={name:i for i,name in enumerate(data['names'])}
    counts=validate_grips(target,modes)
    rows=samples(folder,meta) if 'auto' in modes else []
    report={}
    for side,(suffix,hand) in enumerate((('l','LeftHand'),('r','RightHand'))):
        mode=modes[side]
        if mode=='source':continue
        missing=any(hand+d+s not in ids for d in DIGITS for s in
                    (('1','2','3','End') if d=='Thumb' else ('1','2','3','4','End')))
        mapped=counts[side]
        if missing or hand not in ids or not mapped:
            if mode!='auto':raise ValueError('Для хвата нужны контролы пальцев. Проверьте профиль персонажа.')
            continue
        hands=[e for key in ('palm_contacts','fingertip_contacts') for e in meta.get(key) or ()
               if e.get('side') in (suffix,None)]
        if hands and mode!='auto':
            raise ValueError('Кисть служит опорой. Выберите автоматический режим хвата для этой руки.')
        # Preserve the contact solver's finger animation on weight-bearing hands.
        if hands:continue
        signals=filtered(rows,meta['source_frames'],side,data['fps']) if mode=='auto' else {}
        count=0
        for i,row in enumerate(data['world']):
            if mode=='auto' and i not in signals:continue
            _digits(row,data['neutral'],ids,hand,mode,signals.get(i),om)
            count+=1
        # Contact and recovered shoulder holds have their own wrist solver.
        if (count and not data.get('recovered_hold') and
                not any(meta.get(k) for k in ('palm_contacts','fingertip_contacts','knee_contacts'))):
            from .hand_articulation import stabilize
            stabilize(data,ids,hand,mode,signals,om)
        report[suffix]=dict(mode=mode,mapped=mapped,samples=count)
    return report
