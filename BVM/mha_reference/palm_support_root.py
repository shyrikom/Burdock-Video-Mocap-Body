"""Lower the hips for palm reach while retaining the evaluated foot targets."""
import math

from .leg_pose import targets
from .sole_surface import heights


def drop_budget(request, span, states, air_clearance):
    # A short-armed character can otherwise hang above its supporting
    # hand. Use additional room only when both soles are clear and no
    # ankle needs compensating IK. Never borrow height from a landing.
    standard = .18*span
    if states != [0,0]:
        return min(request, standard)
    return min(request, max(standard, min(.30*span, air_clearance)))


def lower(layer, pelvis, root_plugs, target, drop, start, end, source_fps, fps,
          states, soles, floor, span, unit, check):
    from maya import cmds
    from maya.api import OpenMaya as om
    from .adapter import solve

    if not any(value > .03 * unit for value in drop.values()):
        return []

    legs = {}
    for side in 'lr':
        key = 'leg.' + side
        limb = target['limbs'].get(key)
        if not limb or not limb.get('contact'):
            return []
        plugs = [ctrl + '.rotate' + axis for ctrl in limb['controls'] for axis in 'XYZ']
        legs[key] = (dict(limb, point=limb['joints'][-1]), plugs)
    plugs = root_plugs + [plug for _, channels in legs.values() for plug in channels]
    curves = {}
    for plug in plugs:
        matches = cmds.animLayer(layer, q=True, findCurveForPlug=plug)
        if not matches:
            return []
        if isinstance(matches, (list, tuple)):
            if len(matches) != 1:
                return []
            matches = matches[0]
        curves[plug] = matches

    def matrix(node):
        return cmds.xform(node, q=True, ws=True, matrix=True)

    def position(mat):
        return om.MVector(*mat[12:15])

    def budget(reference):
        hip, knee, ankle = map(position, reference)
        delta = hip - ankle
        thigh, shin = hip - knee, ankle - knee
        a, b = thigh.length(), shin.length()
        horizontal = delta.x**2 + delta.z**2
        vertical = (a + b - .08 * unit)**2 - horizontal
        if vertical <= 0.:
            return 0.
        reach = delta.y + math.sqrt(vertical)
        if delta.y > 0.:
            # A low torso target must not make a long supporting leg buckle.
            knee_limit = max(0., thigh.angle(shin) - math.radians(20.))
            min_vertical = a*a + b*b - 2*a*b*math.cos(knee_limit) - horizontal
            if min_vertical > 0.:
                reach = min(reach, delta.y - math.sqrt(min_vertical))
        return max(0., reach)

    desired = {f: max(0., (drop.get(f-1, 0.) + 2*drop.get(f, 0.) + drop.get(f+1, 0.)) / 4)
               for f in range(min(drop), max(drop)+1)}
    # The wrist reaches the floor before a short arm can make up the
    # entire height error. Anticipate the descent only during clear flight.
    first = min(desired)
    stride = .055 * span * 24 / fps
    for f in range(min(max(desired)-1, first+round(.12*fps)), max(first-round(.10*fps),start)-1,-1):
        request = min(.30*span,desired.get(f+1,0.))-stride
        if request <= desired.get(f,0.):
            continue
        i = round((f-start)*source_fps/fps)
        j = round((f+1-start)*source_fps/fps)
        if i>=len(states) or any(pair != [0,0] for pair in states[i:j+1]):
            continue
        cmds.currentTime(f, update=True)
        if min(heights(soles).values())-floor > request+.18*span:
            desired[f] = request
    sections = {}
    for step in range(min(desired)*4, max(desired)*4+1):
        check()
        frame = step / 4.
        t = frame - int(frame)
        amount = (1-t)*desired[int(frame)] + t*desired.get(int(frame)+1, 0.)
        if amount <= .03*unit:
            continue
        cmds.currentTime(frame, update=True)
        source = min(len(states)-1, round((frame-start)*source_fps/fps))
        low = heights(soles)
        if set(low) != set(legs):
            return []
        amount = drop_budget(amount, span, states[source], min(low.values())-floor-.18*span)
        references = {}
        clearances = {}
        for index, (key, (limb, _)) in enumerate(legs.items()):
            reference = [matrix(node) for node in limb['joints']]
            # Positive or uncertain contact keeps the ankle fixed. A clearly
            # airborne foot can follow the hips only inside its floor clearance.
            clearance = max(0., low[key] - floor - .18*span) if states[source][index] == 0 else 0.
            references[key] = reference
            clearances[key] = clearance
            amount = min(amount, clearance + budget(reference))
        sections[step] = [amount, matrix(pelvis), references, clearances, low]
    rate = .055 * span * 24 / fps / 4
    for order, direction in ((sorted(sections), 1), (sorted(sections, reverse=True), -1)):
        for step in order:
            prior = sections.get(step-direction, (0.,))[0]
            sections[step][0] = min(sections[step][0], prior+rate)

    edited = {}
    for step, (amount, _, _, clearances, _) in sections.items():
        if amount > .03*unit:
            edited[step] = set(root_plugs)
            for key, (_, channels) in legs.items():
                if amount > clearances[key]:
                    edited[step].update(channels)
    boundaries = {}
    for step, channels in edited.items():
        for neighbor in (step-1, step+1):
            if start*4 <= neighbor <= end*4:
                untouched = channels - edited.get(neighbor, set())
                if untouched:
                    boundaries.setdefault(neighbor, set()).update(untouched)
    for step, channels in boundaries.items():
        cmds.currentTime(step/4., update=True)
        boundaries[step] = {plug: cmds.getAttr(plug) for plug in sorted(channels)}

    original_keys = {}
    applied = []
    accepted = False
    try:
        for step in sorted(edited.keys() | boundaries.keys()):
            check()
            frame = step / 4.
            cmds.currentTime(frame, update=True)

            def write(plug, value):
                time = (frame, frame)
                curve = curves[plug]
                if (curve, frame) not in original_keys:
                    values = cmds.keyframe(curve, q=True, time=time, valueChange=True)
                    tangents = ()
                    if values:
                        tangents = (cmds.keyTangent(curve, q=True, time=time, inTangentType=True)[0],
                                    cmds.keyTangent(curve, q=True, time=time, outTangentType=True)[0])
                    original_keys[curve, frame] = (values, tangents)
                cmds.setKeyframe(plug, time=frame, value=value, animLayer=layer,
                                 inTangentType='linear', outTangentType='linear')
                cmds.currentTime(frame, update=True)

            for plug, value in boundaries.get(step, {}).items():
                write(plug, value)
            if step not in edited:
                continue
            amount, goal, references, clearance, original_heights = sections[step]
            goal[13] -= amount
            gap = solve(root_plugs, {pelvis: goal}, position_only=True, tolerance=.001*unit,
                        iterations=15, strict=False, writer=write)
            if gap and gap > .001*unit:
                return []
            for key, (limb, channels) in legs.items():
                if amount <= clearance[key]:
                    continue
                reference = references[key]
                ankle = reference[-1].copy()
                ankle[13] -= clearance[key]
                try:
                    goals = targets(limb, ankle, [*reference, reference[-1]])
                except ValueError:
                    return []
                gap = solve(channels, goals, tolerance=.001*unit, iterations=90,
                            strict=False, writer=write)
                if gap and gap > .001*unit:
                    return []
            current_heights = heights(soles)
            for key in legs:
                expected = original_heights[key] - min(amount, clearance[key])
                if abs(current_heights[key]-expected) > .10*unit:
                    return []
            applied.append(amount / unit)
        accepted = True
    finally:
        if not accepted:
            for (curve, frame), (values, tangents) in original_keys.items():
                time = (frame, frame)
                if values:
                    cmds.keyframe(curve, edit=True, time=time, valueChange=values[0], absolute=True)
                    cmds.keyTangent(curve, edit=True, time=time,
                                    inTangentType=tangents[0], outTangentType=tangents[1])
                else:
                    cmds.cutKey(curve, time=time, clear=True)
    return applied
