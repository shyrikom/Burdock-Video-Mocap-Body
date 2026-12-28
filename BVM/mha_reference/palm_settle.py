"""Refine stationary palm holds after the initial arm and fingertip passes.

The wrist can reach the floor and still slide horizontally when the actor and
the rig have different proportions. Keep the measured motion relative to the
hold, bend the elbow as in the source and use any available clavicle aim to
make up the reach. Discard an infeasible correction on this layer alone.
"""
import math

from . import fk_interpolation
from .leg_pose import targets
from .shoulder_aim import aim_control
from .sole_surface import heights, weighted_regions
from .support_window import influence, restore, sample_keys, seed


def windows(meta, start, end, fps):
    """Independent flat holds, including a contiguous release on the same fingers."""
    frames = meta.get('source_frames')
    rate = meta.get('fps')
    if not frames or not rate or fps <= 0 or end <= start:
        return
    palms = meta.get('palm_contacts') or []
    tips = meta.get('fingertip_contacts') or []
    pad = math.ceil(.14*rate)

    def at(i):
        return max(start, min(end, start+(i-frames[0])*fps/rate))

    for item in palms:
        a,b,side = item['start'],item['end'],item['side']
        if side not in ('l','r') or item.get('kind') != 'flat' or not frames[0] <= a < b <= frames[-1]:
            continue
        tip = next((x for x in tips if x['side']==side and x['start']==b+1), None)
        release = tip['end'] if tip else b
        if release < b or release > frames[-1]:
            continue
        if any(x is not item and x is not tip and x['side']==side and
               x['start']<=release+2*pad and x['end']>=a-2*pad for x in palms+tips):
            continue
        lo,hi = at(a),at(b)
        if hi-lo >= 1. and b-a >= 2:
            yield side,(at(a-pad),lo,at(release),at(release+pad)),hi


def reach_turn(distance, arm, radius, opening):
    """Signed shoulder correction from the clavicle, shoulder and wrist triangle."""
    if min(distance,arm,radius)<1.e-8 or not abs(radius-arm) <= distance <= radius+arm:
        raise ValueError('Опора недостижима без растяжения руки.')
    cosine = (distance*distance + radius*radius - arm*arm)/(2.*distance*radius)
    return opening - math.acos(max(-1.,min(1.,cosine)))


def _channels(c,layer,arm,control):
    if len(arm['controls']) != 3 or len(arm['joints']) != 3:
        return []
    plugs = [ctrl+'.rotate'+a for ctrl in arm['controls'] for a in 'XYZ']
    plugs.extend(control+'.translate'+a for a in 'XYZ')
    curves = []
    for p in plugs:
        if not c.getAttr(p,keyable=True) or c.getAttr(p,lock=True):
            return []
        name = c.animLayer(layer,q=True,findCurveForPlug=p)
        if isinstance(name,(tuple,list)):
            name = name[0] if len(name)==1 else None
        if not name or name in curves:
            return []
        curves.append(name)
    return curves


def fit(layer,target,meta,start,end,fps,soles,floor,cancelled,data,mapping):
    spans = list(windows(meta,start,end,fps))
    if not spans or not soles or floor is None:
        return {}
    import maya.cmds as c
    import maya.api.OpenMaya as om
    from .adapter import RigError
    from .support_fk import SupportWriter

    writer = SupportWriter(layer)
    unit = om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    tick = om.MTime(1.,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())/om.MTime.ticksPerSecond()
    transform = om.MMatrix(mapping)
    source_fps = meta['fps']
    contact_y = floor+.30*unit

    def check():
        if cancelled():
            raise ValueError('Перенос отменён.')

    def move(t):
        check()
        c.currentTime(t,update=True)

    def mat(node):
        return c.xform(node,q=True,ws=True,m=True)

    def xyz(m):
        return om.MVector(*m[12:15])

    def captured(t,index):
        i = min(len(data['world'])-1,max(0.,(t-start)*source_fps/fps))
        a = int(i)
        b = min(a+1,len(data['world'])-1)
        p,q = [xyz(data['world'][k][index]) for k in (a,b)]
        return (p+(q-p)*(i-a))*transform

    def orientation(m):
        return om.MTransformationMatrix(om.MMatrix(m)).rotation(asQuaternion=True)

    def rotated_height(row,rotation):
        """Predict clearance from the actual fingers in the proposed wrist frame."""
        original = om.MMatrix(row['ref'][-1])
        pose = om.MTransformationMatrix(original)
        q = pose.rotation(asQuaternion=True)
        if abs(sum(x*y for x,y in zip(q,rotation))) < math.cos(math.radians(4.)):
            raise ValueError('Запястье меняет направление на опоре.')
        pose.setRotation(rotation)
        row['pose'] = list(pose.asMatrix())
        delta = original.inverse()*pose.asMatrix()
        lows = []
        for name,ids in skin:
            mesh = om.MFnMesh(om.MSelectionList().add(name).getDagPath(0))
            v = mesh.getPoints(om.MSpace.kWorld)
            lows.append(min((om.MPoint(v[i].x*unit,v[i].y*unit,v[i].z*unit)*delta).y for i in ids['hand']))
        return min(lows)

    def collect(times):
        rows = []
        for t in times:
            move(t)
            ref = [mat(n) for n in arm['joints']]
            h,e,w = map(xyz,ref)
            span = (h-e).length()+(w-e).length()
            rows.append(dict(t=t,ref=ref,h=h,e=e,w=w,span=span,base=heights(skin)['hand'],
                             feet=heights(soles),source=captured(t,hand_index),
                             contact=window[1]-tick*.51 <= t <= window[2]+tick*.51,
                             flat=window[1]-tick*.51 <= t <= high+tick*.51,
                             weight=influence(t,window)))
        return rows

    def prepare(rows,flat):
        # Only lock the wrist angle when it is stationary in the capture.
        # Start the roll onto the fingers at the original fractional sample.
        source = flat[0]['source']
        if flat[0]['span']<unit or max((r['source']-source).length() for r in flat)>.016*flat[0]['span']:
            raise ValueError('В исходном видео кисть движется.')
        ref = min(flat,key=lambda r:abs(r['t']-round((window[1]+high)/2)))
        anchor = orientation(ref['ref'][-1])
        a = int(round((window[1]-start)*source_fps/fps))
        b = min(len(data['world'])-1,int(round((high-start)*source_fps/fps)))
        rotations = [orientation(data['world'][i][hand_index]) for i in range(a,b+1)]
        rigid = all(abs(sum(x*y for x,y in zip(q,rotations[0])))>=math.cos(math.radians(.5)) for q in rotations)
        width = fps/source_fps
        before = min(rows,key=lambda r:abs(r['t']-(window[1]-width)))
        after = min(rows,key=lambda r:abs(r['t']-(high+width)))
        for r in rows:
            r['pose'] = r['ref'][-1]
            low = r['base']
            if rigid and before['t']-tick*.5 <= r['t'] <= after['t']+tick*.5:
                move(r['t'])
                aim = anchor
                if not r['flat']:
                    first = r['t'] < window[1]
                    adjacent = before if first else after
                    boundary = window[1] if first else high
                    amount = (r['t']-boundary)/(adjacent['t']-boundary)
                    aim = om.MQuaternion.slerp(anchor,orientation(adjacent['ref'][-1]),amount)
                low = rotated_height(r,aim)
            r['y'] = r['w'].y+contact_y-low
        return sum((r['w']-r['source'] for r in flat),om.MVector())/len(flat)

    def solve(rows):
        flat = [r for r in rows if r['flat']]
        touching = [r for r in rows if r['contact']]
        if not flat or not touching:
            raise ValueError('Не хватает отсчётов опоры.')
        center = prepare(rows,flat)
        samples = []
        for row in rows:
            t,w,weight = row['t'],row['w'],row['weight']
            if weight<1.e-6 and not row['contact']:
                continue
            move(t)
            goal = row['source']+center
            edge = touching[0] if t<window[1] else touching[-1]
            goal.y = row['y'] if row['contact'] else max(row['y'],w.y+edge['y']-edge['w'].y)
            goal = w+(goal-w)*weight
            if (goal-w).length()>.24*row['span']:
                raise ValueError('Поправка выходит за пределы досягаемости.')

            # Use the source elbow angle. Clamping only to maximum reach
            # straightens the arm on impact even when the actor bends it.
            pivot = xyz(mat(collar))
            axis = row['h']-pivot
            desired = goal-pivot
            src_h = captured(t,arm_index)
            src_e = captured(t,elbow_index)
            u,v = src_e-src_h,row['source']-src_e
            one,two = row['e']-row['h'],w-row['e']
            if min(u.length(),v.length(),one.length(),two.length(),axis.length(),desired.length()) < .01*unit:
                raise ValueError('Не удалось определить направление руки.')
            alpha = one.angle(two)*(1.-weight) + u.angle(v)*weight
            reach = math.sqrt(max(0.,one.length()**2+two.length()**2+2*one.length()*two.length()*math.cos(alpha)))
            angle = axis.angle(desired)
            theta = reach_turn(desired.length(),min(reach,row['span']-.04*unit),axis.length(),angle)
            # On a shorter rig, let the elbow open if necessary. Keep the
            # shoulder limit and a small bend, and verify the actual palm.
            limit = math.radians(21.)
            if theta > limit and angle > limit:
                nearest = reach_turn(desired.length(),row['span']-.04*unit,axis.length(),angle)
                if nearest <= limit:
                    theta = limit
            if abs(theta)>limit or min(angle,math.pi-angle)<1.e-6:
                raise ValueError('Нужен слишком большой поворот плечевого пояса.')
            if abs(theta)>1.e-6:
                turn = om.MQuaternion(theta,(axis^desired).normal())
                aim = mat(control)
                aim[12:15] = list(pivot+(xyz(aim)-pivot).rotateBy(turn))
                writer.translate(t,control,aim,.001*unit)
            hand = row['pose'].copy()
            hand[12:15] = list(goal)
            goals = targets(arm,hand,[*row['ref'],row['ref'][-1]])
            writer.leg(t,arm,goals,.003)
            current = xyz(mat(wrist))
            after = heights(skin)['hand']
            if (current-goal).length()>.02*unit or (row['contact'] and abs(after-contact_y)>.15*unit):
                raise ValueError('Кисть не достигла опоры.')
            if (after<min(floor,row['base'])-.02*unit or
                    any(abs(row['feet'][k]-v)>.02*unit for k,v in heights(soles).items())):
                raise ValueError('Изменились другие опоры.')
            samples.append(dict(frame=t,side=side,flat=row['flat'],contact=row['contact'],
                                before_mm=10*(row['base']-floor)/unit,after_mm=10*(after-floor)/unit,
                                angle=math.degrees(theta),shift_mm=10*(current-w).length()/unit))
        return center,samples

    def verify(times,center):
        # No key at these times. An Euler discontinuity can be invisible at
        # every original key, yet send the wrist below the floor between them.
        peak = 0.
        for a,b in zip(times,times[1:]):
            t = .5*(a+b)
            if t<window[1] or t>window[2]:
                continue
            move(t)
            shift = xyz(mat(wrist))-(captured(t,hand_index)+center)
            error = math.hypot(shift.x,shift.z)/unit
            gap = (heights(skin)['hand']-floor)/unit
            if error>.5 or not -.025<=gap<=.65:
                raise ValueError('Между ключами потеряна опора кисти.')
            peak = max(peak,error)
        return peak*10

    reports,review,verified = [],[],[]
    for side,window,high in spans:
        control = aim_control(target,side)
        collar = target['entries'].get('clavicle.'+side,{}).get('source')
        arm = target['limbs'].get('arm.'+side)
        flag = dict(side=side,frame=round((window[1]+high)/2))
        if not (arm and collar and control):
            review.append(flag)
            continue
        curves = _channels(c,layer,arm,control)
        if not curves:
            review.append(flag)
            continue
        wrist = arm['joints'][-1]
        arm = dict(arm,point=wrist)
        skin = weighted_regions({'hand':{wrist,*(c.listRelatives(wrist,ad=True,type='joint',fullPath=True) or [])}})
        if not skin:
            review.append(flag)
            continue
        prefix = 'Left' if side=='l' else 'Right'
        hand_index,arm_index,elbow_index = [data['names'].index(prefix+n) for n in ('Hand','Arm','ForeArm')]
        original = {n:list(zip(c.keyframe(n,q=True,tc=True) or [],c.keyframe(n,q=True,vc=True) or []))
                    for n in curves}
        if not all(original.values()):
            review.append(flag)
            continue
        try:
            fk_interpolation.align(arm['controls'],curves,window,fps,tick,writer.to_rad,check)
            times,keys = sample_keys(c,curves,window,fps,source_fps,start,tick)
            rows = collect(times)
            seed(c,keys,times,tick)
            center,samples = solve(rows)
            fk_interpolation.align(arm['controls'],curves,window,fps,tick,writer.to_rad,check)
            verified.append(verify(times,center))
            reports.extend(samples)
        except (ValueError,RigError) as exc:
            check()
            restore(c,original,[start,end],tick)
            flag['reason'] = str(exc)
            review.append(flag)
    return dict(samples=reports,review=review,midpoint_error_mm=max(verified,default=None),
                direct=writer.accepted,fallback=writer.fallback)
