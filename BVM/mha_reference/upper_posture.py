"""Distribute excessive neck bend and balance a recovered two-hand hold."""
import math

from .body_consistency import _curve
from .pose_consistency import smooth


def _soft_limit(angle, threshold, width):
    # Continuous velocity through the threshold, with no flip at zero.
    excess = max(0., abs(angle) - threshold)
    return math.copysign(excess - width * math.tanh(excess / width), angle)


def _corrections(lateral, up, forward, chest, head, hand_axis, weighted):
    """Pitch and bank only. A turn to look over a shoulder remains independent."""
    across = lateral * chest
    chest_up = up * chest
    head_side, gaze = lateral * head, forward * head
    bank = math.asin(max(-1., min(1., head_side * chest_up)))
    pitch = math.asin(max(-1., min(1., gaze * chest_up)))
    rack = 0.
    if hand_axis is not None:
        # Only for a recovered, symmetric shoulder-high hold on two planted feet.
        # The two wrists must face the same way as the shoulder line.
        if hand_axis * across > .86 and chest_up * up > .32:
            roll = math.asin(max(-1., min(1., hand_axis * up)))
            rack = -.91 * max(-.35, min(.35, _soft_limit(roll, .015, .022)))
    # The rack correction itself removes most of the apparent neck tilt.
    tilt = 0. if hand_axis is not None else max(-.23, min(.23, _soft_limit(bank, .28, .12) * .77))
    tilt *= smooth((.94 - abs(gaze * chest_up)) / .23)
    # A deep bend with a forward gaze can drive all extension into the neck.
    # Avoid straightening an inversion, an intentional bow or a backwards look.
    upright = smooth((chest_up * up - .12) / .32)
    bend = smooth((chest_up * gaze) / .55)
    aligned = smooth((head_side * across - .30) / .45)
    release = min(.32, _soft_limit(max(0., pitch), .59, .11)) * upright * bend * aligned
    if weighted:
        # Do not move the support chain, including its chest and shoulders.
        release = 0.
    return rack, tilt, release


def refine(data, recovered=False, weighted=False):
    import maya.api.OpenMaya as om
    ids = {name:i for i,name in enumerate(data['names'])}
    chain = ('Spine1','Spine2','Chest','Neck1','Neck2','Head')
    if not all(k in ids for k in chain + ('LeftLeg','RightLeg','LeftHand','RightHand')):
        return {}
    rest, frames = data['neutral'], data['world']
    if len(frames) < 5:
        return {}

    def point(row, name):
        return om.MVector(*row[ids[name]][12:15])

    up = om.MVector(0.,1.,0.)
    left = point(rest,'LeftLeg') - point(rest,'RightLeg')
    left.y = 0.
    if left.length() < 1.e-5:
        return {}
    left.normalize()
    forward = left ^ up
    # Correct only the sideways part of a compression-related spine drift.
    # Arm occlusion and grip recovery never decide whether the feet bear load.
    from .support_stance import influence
    phases = data.get('support_phases') or ()
    strengths = [0.]*len(frames)
    for phase in phases:
        for i in range(phase['start'],phase['end']):
            strengths[i] = influence(phase,i,len(frames),data['fps'])
    centered = ('Spine1','Spine2','Neck1','Neck2') if phases else ()
    inverse = {k:om.MMatrix(rest[ids[k]]).inverse() for k in ('Chest','Head')+centered}
    axes, signals = [], []
    for row in frames:
        chest, head = (inverse[k] * om.MMatrix(row[ids[k]]) for k in ('Chest','Head'))
        hands = None
        if recovered and not weighted:
            hands = (point(row,'LeftHand') - point(row,'RightHand')).normal()
        rack_axis = forward
        if hands is not None:
            rack_axis = (hands ^ up).normal()
        axes.append((rack_axis, forward * head, left * chest, left * head))
        signals.append(_corrections(left, up, forward, chest, head, hands, weighted))

    def turn(theta, axis):
        if abs(theta) < 1.e-8 or axis.length() < .99:
            return om.MMatrix()
        return om.MQuaternion(theta, axis).asMatrix()

    # Transfer uses independent world targets. Rotate the entire recovered
    # grip in the chest frame so the bar does not twist relative to the palms.
    prefixes = tuple(s+t for s in ('Left','Right') for t in ('Shoulder','Arm','ForeArm','Hand'))
    arms = [idx for k,idx in ids.items() if k.startswith(prefixes)]
    counts = [0,0,0]
    width = max(1, round(.075 * data['fps']))
    curves = [_curve([v[0]]*width + list(v) + [v[-1]]*width, data['fps'])[width:-width]
              for v in zip(*signals)]
    for i,(rack,tilt,release) in enumerate(zip(*curves)):
        if not strengths[i] and max(abs(rack), abs(tilt), abs(release)) < .0001:
            continue
        row = frames[i]
        for j,value in enumerate((rack,tilt,release)):
            counts[j] += int(abs(value) > .001)
        rack_axis, gaze, side, head_side = axes[i]
        for name,body,skull in zip(chain,(.24,.62,1.,.65,.32,0.),(0.,0.,0.,.29,.68,1.)):
            if not skull and not rack and not release and name not in centered:
                continue
            m = row[ids[name]]
            delta = turn(rack * body, rack_axis) * turn(-.52 * release * body, side)
            delta *= turn(-tilt * skull, gaze) * turn(.42 * release * skull, head_side)
            rotated = om.MMatrix(m) * delta
            if name in centered and strengths[i]:
                vertical = (up * (inverse[name] * rotated)).normal()
                bank = vertical * left
                # Minimal swing toward the sagittal plane. Preserve flexion,
                # axial twist, the levelled shoulders, and the head target.
                if vertical * up > .32 and abs(bank) > .0001:
                    amount = strengths[i]*.89*bank*smooth((vertical * up-.32)/.23)
                    toward = (vertical-left*amount).normal()
                    rotated *= om.MQuaternion(vertical,toward).asMatrix()
            m[:12] = list(rotated)[:12]
        if rack:
            delta = turn(rack,rack_axis)
            center = point(row,'Chest')
            for idx in arms:
                m = row[idx]
                pos = om.MVector(*m[12:15])
                m[:12] = list(om.MMatrix(m) * delta)[:12]
                m[12:15] = list(center + (pos - center) * delta)
    return {key:n for key,n in zip(('hold','bank','extension'),counts) if n}
