"""Target-space leg clearance before the existing reach and sole fit."""
import math
from statistics import median
from .pose_consistency import smooth


def stance_delta(bounds,length):
    # Lateral and longitudinal extents in the stance basis. A fore-aft
    # split or an intentionally crossed pose must not become a wide stance.
    left,right = bounds
    if ((left[0]+left[1]) <= (right[0]+right[1]) or
            min(left[3],right[3])-max(left[2],right[2])<.06*length):
        return 0.
    overlap = right[1]-left[0]
    if overlap<0 or overlap>.18*length:
        return 0.
    return (overlap+.018*length)*.5


def opening_stance(rows,goals,states,fps,shapes,unit,start,events):
    import maya.api.OpenMaya as om
    import maya.cmds as c
    hold = max(3, round(.15*fps))
    if len(rows)<hold or any(s!=[3,3] for s in states[:hold]):
        return 0.
    row = rows[0]
    length = min(sum(r['lengths']) for r in row)
    if any(r['hip'][1]-r['ankle'][1]<.75*length for r in row):
        return 0.
    lateral = om.MVector(*row[0]['hip'])-om.MVector(*row[1]['hip'])
    lateral.y = 0.
    if lateral.length()<.05*length:
        return 0.
    lateral.normalize()
    forward = lateral^om.MVector(0.,1.,0.)
    c.currentTime(start,update=True)
    bounds = []
    for side,key in enumerate(('leg.l','leg.r')):
        transform = om.MMatrix(row[side]['point']).inverse()*om.MMatrix(goals[0][side])
        points = []
        for name,ids in shapes:
            if key not in ids:
                continue
            vertices = om.MFnMesh(om.MSelectionList().add(name).getDagPath(0)).getPoints(om.MSpace.kWorld)
            for i in ids[key]:
                v = vertices[i]
                p = om.MPoint(v.x*unit,v.y*unit,v.z*unit)*transform
                points.append(om.MVector(p.x,p.y,p.z))
        if not points:
            return 0.
        x = [p*lateral for p in points]
        z = [p*forward for p in points]
        bounds.append((min(x),max(x),min(z),max(z)))
    amount = stance_delta(bounds,length)
    if amount<=0.:
        return 0.
    # Translate the entire initial hold and its roll by the same offset.
    # Bridge a single missed label, then fade only during the free swing.
    for s,sign in enumerate((1.,-1.)):
        end = 0
        while end<len(states) and (states[end][s]>0 or
                (end+1<len(states) and states[end+1][s]>0)):
            end+=1
        release = end
        while release<len(states) and states[release][s]==0 and release-end<round(.25*fps):
            release+=1
        # Heel pivots are stored in world space for the subframe pass.
        # The ball pivot is sampled later, after applying these offsets.
        for event in events:
            if (event['limb']==('leg.l','leg.r')[s] and event['start']<start+end
                    and event.get('heel_anchor')):
                for k in (0,2):
                    event['heel_anchor'][k] += sign*amount*lateral[k]
        for i in range(release):
            weight = 1. if i<end else 1.-smooth((i-end+1)/(release-end+1))
            for k in (0,2):
                goals[i][s][12+k] += sign*weight*amount*lateral[k]
    return amount/unit


def guide_hops(rows,goals,states,data,fps,mapping,camera):
    """Correct a persistent side swap only with corroborating image evidence."""
    import maya.api.OpenMaya as om
    from .observed_pose import hop_observations
    samples = data.get('pose_observations')
    spans = hop_observations(data,samples)
    guides = {}
    if not spans or not mapping or not camera:
        return guides
    right = om.MVector(*(r[0] for r in camera))*om.MMatrix(mapping)
    right.y = 0.
    right.normalize()
    for side,a,b,pixels,sign in spans:
        other = 1-side
        rate = data['fps']/fps
        across = right*sign
        forward = across^om.MVector(0.,1.,0.)
        outward = across*(1 if side==0 else -1)
        length = sum(rows[0][side]['lengths'])
        series = []
        for i,row in enumerate(rows):
            j = round(i*rate)
            if not a<=j<b or states[i][side]!=0:
                continue
            hips = [om.MVector(*r['hip']) for r in row]
            center = (hips[0]+hips[1])*.5
            def ankle(s):
                p = om.MPoint(*row[s]['ankle'])*om.MMatrix(row[s]['point']).inverse()*om.MMatrix(goals[i][s])
                return om.MVector(p.x,p.y,p.z)
            free,base = ankle(side),ankle(other)
            lateral = (hips[0]-hips[1]).normal()*across
            series.append((i,j,center,free,base,lateral))
        if len(series)<.55*fps or min(r[-1] for r in series)<.7:
            continue
        if sum((free-base)*outward<.02*length for _,_,_,free,base,_ in series)<.10*len(series):
            continue
        depth = median((free-center)*forward for _,_,center,free,_,_ in series)
        width = max(1,round(.045*data['fps']))
        # Start guiding the knee before toe-off. Waiting for the first
        # airborne frame would compress the entire correction into takeoff.
        lead = max(1,round(.22*data['fps']))
        for i,row in enumerate(rows):
            j = min(len(samples)-1,round(i*rate))
            if not a-lead<j<b+lead:
                continue
            hips = [om.MVector(*r['hip']) for r in row]
            if (hips[0]-hips[1]).normal()*across<.7:
                continue
            center = (hips[0]+hips[1])*.5
            weight = smooth(min((j-a+lead)/lead,(b+lead-1-j)/lead))
            for s in (side,other):
                xs = [(r[6+s][0]-(r[4][0]+r[5][0])*.5)*sign for r in
                      samples[max(j-width,0):j+width+1] if min(r[6+s][2],r[4][2],r[5][2])>.55]
                direction = 1 if s==0 else -1
                x = median(xs)*.23/pixels if xs else .11*direction
                desired = min(.29,max(.085,x*direction))*length*direction
                guides[i,s] = (across,forward,center*across+desired,weight,length,False)
        for i,j,center,free,base,lateral in series:
            fade = smooth(min(j-a+1,b-j if b<len(samples) else b)/(.13*data['fps']))
            if fade<=0.:
                continue
            # Use a local median of the measured knee and ankle positions,
            # in units of the observed hip span, never the video resolution.
            def offset(idx):
                xs = [(r[idx][0]-(r[4][0]+r[5][0])*.5)*sign for r in
                      samples[max(j-width,a):min(j+width+1,b)] if min(r[idx][2],r[4][2],r[5][2])>.55]
                if not xs:
                    return None
                return max(-.34,min(.34,median(xs)*.23/pixels))*length
            x = offset(8+side)
            if x is None:
                continue
            # Keep the supporting foot in place; move only the free ankle.
            # Limit isolated depth overshoots around the repeated swing.
            width_goal = x*(1 if side==0 else -1)
            limit = (base-center)*outward+.19*length
            width_goal = max(width_goal,limit,.115*length)
            z = (free-center)*forward
            z_goal = depth+.17*length*math.tanh((z-depth)/(.17*length))
            displacement = outward*(width_goal-(free-center)*outward)+forward*(z_goal-z)
            displacement *= fade
            goal = goals[i][side]
            for axis in (0,2):
                goal[12+axis] += displacement[axis]
            if (i,side) in guides:
                guides[i,side] = guides[i,side][:-1]+(True,)
    return guides


def hop_pole(pole,axis,midpoint,radius,guide):
    """Use the free swivel of a two-link chain without altering its reach."""
    import maya.api.OpenMaya as om
    across,forward,x,fade,length,_ = guide
    tangent = across-axis*(axis*across)
    if tangent.length()<.35 or radius<1.e-6:
        return pole
    amount = .42*math.tanh((x-midpoint*across)/(.45*max(radius,.25*length)*tangent.length()))
    tangent.normalize()
    front = axis^tangent
    if front*forward<0:
        front = -front
    desired = tangent*amount + front*math.sqrt(1.-amount*amount)
    if pole*desired<-.85:
        return pole
    angle = math.atan2(axis*(pole^desired),pole*desired)
    turn = max(-1.45,min(1.45,angle))*fade
    return pole.rotateBy(om.MQuaternion(turn,axis))
