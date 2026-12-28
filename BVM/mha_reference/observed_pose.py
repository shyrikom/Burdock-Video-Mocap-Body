"""Use the video landmarks to disambiguate sustained occlusion and single-leg hops."""
import math
from statistics import median
from zipfile import ZipFile, BadZipFile

from .pose_consistency import smooth


def tracking(native, frames, upper=False):
    """Optional for old standalone results. Never realign by array length alone."""
    path = native/'body_tracking.npz'
    if not path.is_file() or not frames:
        return None
    try:
        import numpy as np
        with ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > 48*1024*1024:
                return None
        with np.load(path,allow_pickle=False) as cache:
            source,points = cache['source_frames'],cache['xyc']
            if source.ndim != 1 or points.shape != (len(source),33,3):
                return None
            indices = np.searchsorted(source,frames)
            if not np.array_equal(source[indices],frames):
                return None
            chosen=[7,8,11,12] if upper else [13,14,15,16,23,24,25,26,27,28]
            selected = points[indices][:,chosen,:]
            if not np.isfinite(selected).all() or np.any((selected[:,:,2]<0)|(selected[:,:,2]>1)):
                return None
            return selected.round(4).tolist()
    except (ImportError,ValueError,KeyError,IndexError,TypeError,EOFError,OSError,BadZipFile):
        return None


def observations(folder, data, meta, upper=False):
    samples = data.get('upper_observations' if upper else 'pose_observations')
    if samples is None:
        samples = tracking(folder.parent/'demo/body',meta['source_frames'],upper)
    if not isinstance(samples,list) or len(samples)!=len(data['world']):
        return None
    for row in samples:
        if not isinstance(row,list) or len(row)!=(4 if upper else 10):
            return None
        for point in row:
            if (not isinstance(point,list) or len(point)!=3 or
                    not all(type(v) in (int,float) and math.isfinite(v) for v in point)
                    or not 0<=point[2]<=1):
                return None
    return samples


def hidden_side(samples, states, bends, fps):
    # Require a sustained two-foot squat with one arm missing essentially
    # throughout. A transient occlusion or a visible asymmetric pose wins.
    if (not samples or len(samples)<fps or not states or len(states)!=len(samples)
            or any(s!=[3,3] for s in states) or not bends
            or min(max(pair) for pair in bends)>math.radians(35)
            or max(min(pair) for pair in bends)<math.radians(80)):
        return None
    for side in (0,1):
        hidden = sum(max(row[side][2],row[side+2][2])<.28 for row in samples)
        seen = sum(min(row[1-side][2],row[3-side][2])>.75 for row in samples)
        if min(hidden,seen)>.95*len(samples):
            return side
    return None


def recover_grip(data, samples):
    side = hidden_side(samples,data['states'],data['knee_bend'],data['fps'])
    if side is None:
        return None
    import maya.api.OpenMaya as om
    names,rest,frames = data['names'],data['neutral'],data['world']
    ids = {name:i for i,name in enumerate(names)}
    hidden,seen = ('Left','Right') if side==0 else ('Right','Left')
    if not all(prefix+joint in ids for prefix in (seen,hidden)
               for joint in ('Leg','Shoulder','Arm','ForeArm','Hand')) or 'Chest' not in ids:
        return None

    def pos(row,key):
        return om.MVector(*row[ids[key]][12:15])

    # Both hands must already be high and folded near the shoulders. Avoid
    # mirroring an unrelated arm swing, e.g. a one-handed reach for the floor.
    for prefix in (seen,hidden):
        length = sum((pos(rest,prefix+a)-pos(rest,prefix+b)).length()
                     for a,b in [('Arm','ForeArm'),('ForeArm','Hand')])
        if length < 1.e-6:
            return None
        arms = [pos(row,prefix+'Hand')-pos(row,prefix+'Arm') for row in frames]
        # The missing wrist can have short excursions away from the grip.
        required = .95 if prefix==seen else .82
        if sum(v.length()<.54*length and abs(v.y)<.30*length for v in arms)<required*len(arms):
            return None
    lateral = (pos(rest,'LeftLeg')-pos(rest,'RightLeg')).normal()
    reflect = om.MMatrix([float(i==j)-2*lateral[i]*lateral[j] if i<3 and j<3 else float(i==j)
                          for i in range(4) for j in range(4)])
    chest = ids['Chest']
    inv = om.MMatrix(rest[chest]).inverse()
    # Estimate the grip from a real visible sample near the median, not
    # from the first frame (which may already be at the bottom of a squat).
    def local_hand(row):
        return (pos(row,seen+'Hand')-pos(row,seen+'Shoulder'))*(inv*om.MMatrix(row[chest])).inverse()
    offsets = [local_hand(row) for row in frames]
    center = om.MVector(*(median(p[i] for p in offsets) for i in range(3)))
    if max((p-center).length() for p in offsets)>.24*length:
        return None
    ref = min(frames,key=lambda row:(local_hand(row)-center).length())
    hand_offset = local_hand(ref)
    hand_local = om.MMatrix(ref[ids[seen+'Hand']])
    inv_ref = (inv*om.MMatrix(ref[chest])).inverse()
    pairs = []
    for name in names:
        if not name.startswith(seen):
            continue
        part = name[len(seen):]
        if part not in ('Arm','ForeArm','Shoulder') and not part.startswith('Hand'):
            continue
        if hidden+part in ids:
            a,b = ids[name],ids[hidden+part]
            local = om.MMatrix(ref[a])*inv_ref
            point = (pos(ref,name)-pos(ref,seen+'Shoulder'))*inv_ref
            pairs.append((a,b,om.MMatrix(rest[b])*reflect*om.MMatrix(rest[a]).inverse(),local,point))
    from .rig_bridge import _blend
    for row in frames:
        # Reflect the visible gesture in the moving chest frame. Conjugate
        # through each bind rotation to preserve bone roll and handedness.
        torso = inv*om.MMatrix(row[chest])
        mirror = torso.inverse()*reflect*torso
        source,goal = pos(row,seen+'Shoulder'),pos(row,hidden+'Shoulder')
        hand = ids[seen+'Hand']
        wrist = om.MMatrix(row[hand])
        row[hand][:12] = list(_blend(row[hand],list(hand_local*inv_ref*torso),.92))[:12]
        row[hand][12:15] = list(pos(row,seen+'Hand')*.08+(source+hand_offset*torso)*.92)
        fingers = wrist.inverse()*om.MMatrix(row[hand])
        for a,b,bind,local,point in pairs:
            # Keep the observed hand span nearly constant in chest space,
            # leaving some give at the elbows and the original torso motion.
            if names[a] in (seen+'Arm',seen+'ForeArm'):
                row[a][:12] = list(_blend(row[a],list(local*torso),.92))[:12]
                row[a][12:15] = list(pos(row,names[a])*.08+(source+point*torso)*.92)
            elif a!=hand and names[a].startswith(seen+'Hand'):
                row[a] = list(om.MMatrix(row[a])*fingers)
            row[b][:12] = list(bind*om.MMatrix(row[a])*mirror)[:12]
            row[b][12:15] = list(goal+(om.MVector(*row[a][12:15])-source)*mirror)
    return hidden


def lifted_intervals(samples,states,fps):
    """Only apply when the same leg remains airborne over repeated landings."""
    if not samples or not states:
        return
    for side in (0,1):
        start = 0
        while start<len(states):
            if states[start][side]!=0:
                start+=1
                continue
            end = start+1
            while end<len(states) and states[end][side]==0:
                end+=1
            if end-start>=.65*fps:
                strikes = sum(states[j][1-side]>0 and states[j-1][1-side]<=0
                              for j in range(start+1,end))
                if strikes>=2:
                    yield side,start,end
            start = end


def hop_observations(data,samples):
    if not samples:
        return []
    result = []
    for side,a,b in lifted_intervals(samples,data['states'],data['fps']):
        good = [row for row in samples[a:b] if min(p[2] for p in row[4:])>.55]
        if len(good)<.55*(b-a):
            continue
        sign = 1 if median(r[4][0]-r[5][0] for r in good)>0 else -1
        span = median(abs(r[4][0]-r[5][0]) for r in good)
        if span<3:
            continue
        ordered = sum((r[6][0]-r[7][0])*sign>.08*span and
                      (r[8][0]-r[9][0])*sign>-.05*span for r in good)
        if ordered>=.90*len(good):
            result.append((side,a,b,span,sign))
    return result
