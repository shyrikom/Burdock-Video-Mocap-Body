"""Transfer the final finger support after the heel of the palm lifts."""
import math

from .contact_track import inside, maya_sample_times
from .leg_pose import targets as chain_targets
from .shoulder_aim import aim_control
from .sole_surface import heights, weighted_regions


def apply(layer, target, meta, start, end, fps, source_fps, soles, floor, cancelled):
    intervals = meta.get('fingertip_contacts')
    if not intervals or not soles or floor is None:
        return {}
    from maya import cmds
    import maya.api.OpenMaya as om
    from .adapter import solve

    def matrix(node):
        return cmds.xform(node, q=True, ws=True, matrix=True)

    def point(transform):
        return om.MPoint(*transform[12:15])

    def descendants(nodes):
        joints = [child for node in nodes for child in
                  [node, *(cmds.listRelatives(node, ad=True, type='joint', fullPath=True) or [])]]
        return set(cmds.ls(joints, long=True)) if joints else set()

    def seek(time):
        if cancelled():
            raise ValueError('Перенос отменён.')
        cmds.currentTime(time, update=True)

    first = meta['source_frames'][0]
    palms = meta.get('palm_contacts', [])
    unit = om.MDistance(1, om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    down = om.MVector(0., -1., 0.)
    max_angle = math.radians(21.)
    angle_per_second = math.radians(285.)
    correction_rate = 125. * unit
    contact_height = floor + .35 * unit
    report = []
    for side in 'lr':
        times = maya_sample_times(intervals, side, first, start, end, source_fps, fps)
        arm = target['limbs'].get('arm.' + side)
        if not times or not arm:
            continue
        plugs = [ctrl + '.rotate' + axis for ctrl in arm['controls'] for axis in 'XYZ']
        if not all(cmds.getAttr(plug, keyable=True) and not cmds.getAttr(plug, lock=True) for plug in plugs):
            continue
        wrist = arm['joints'][-1]
        arm = dict(arm, point=wrist)
        entries = target['entries']
        distal = [entries.get(digit + '3.' + side, {}).get('source') for digit in ('index', 'middle', 'ring', 'pinky')]
        skin = weighted_regions({'tip': descendants([node for node in distal if node]), 'hand': descendants([wrist])})
        if not any('tip' in regions for _, regions in skin):
            continue
        collar = entries.get('clavicle.' + side, {}).get('source')
        control = aim_control(target, side) if collar else None
        collar_plugs = [control + '.translate' + axis for axis in 'XYZ'] if control else []
        parent = cmds.listRelatives(control, parent=True, fullPath=True)[0] if control else None
        rows = []
        for time in times:
            seek(time)
            source = first+(time-start)*source_fps/fps
            tip_support = inside(source, intervals, side)
            palm_support = inside(source, palms, side)
            if palm_support and not tip_support:
                # The existing palm solve covers the hold. Add reach only as it
                # passes into the measured release, within the sampled window.
                palm_support = any(0. <= item['start']-source <= .08*source_fps
                                   for item in intervals if item['side'] == side)
            surface = 'tip' if tip_support else 'hand'
            base = heights(skin)
            reference = [matrix(joint) for joint in arm['joints']]
            shoulder, elbow, hand = map(point, reference)
            span = (elbow-shoulder).length() + (hand-elbow).length()
            values = [cmds.getAttr(plug) for plug in plugs + collar_plugs]
            row = dict(time=time, surface=surface, contact=tip_support or palm_support, base=base,
                       reference=reference, values=values, hand=hand, span=span, angle=0., drop=0.)
            rows.append(row)
            if not row['contact'] or span < unit:
                continue
            row['drop'] = max(0., min(.28*span, base[surface]-contact_height, base['hand']-floor+.05*unit))
            if not control or row['drop'] <= .18*unit:
                continue
            pivot = point(matrix(collar))
            shoulder_axis = shoulder-pivot
            if shoulder_axis.length() < unit:
                continue
            angle = shoulder_axis.angle(down)
            swing = om.MQuaternion(shoulder_axis.normal(), down)
            limit = min(angle, max_angle)
            goal = om.MPoint(hand.x, hand.y-row['drop'], hand.z)
            low = 0.
            for _ in range(12):
                middle = (low+limit)/2
                turned = shoulder_axis.rotateBy(om.MQuaternion.slerp(om.MQuaternion(), swing, middle/max(angle, 1e-8)))
                if (goal-(pivot+turned)).length() > span-.10*unit:
                    low = middle
                else:
                    limit = middle
            row['angle'] = limit

        for row in rows:
            time, base = row['time'], row['base']
            reach_angle = max(other['angle']-angle_per_second*abs(time-other['time'])/fps for other in rows)
            release_drop = max(other['drop']-correction_rate*abs(time-other['time'])/fps for other in rows)
            clearance = max(0., base['hand']-contact_height)
            drop = row['drop'] if row['contact'] else min(clearance, release_drop)
            if drop <= .18*unit and reach_angle <= math.radians(.1):
                continue
            seek(time)
            before_feet = heights(soles)

            def write(plug, value):
                cmds.setKeyframe(plug, time=time, value=value, animLayer=layer,
                                 inTangentType='linear', outTangentType='linear')
                cmds.currentTime(time, update=True)

            if control and reach_angle > math.radians(.1):
                pivot = point(matrix(collar))
                axis = point(row['reference'][0])-pivot
                angle = axis.angle(down)
                swing = om.MQuaternion(axis.normal(), down)
                turn = om.MQuaternion.slerp(om.MQuaternion(), swing, min(1., reach_angle/max(angle, 1e-8)))
                current = point(matrix(control))
                rotated = pivot+(current-pivot).rotateBy(turn)
                inverse = om.MMatrix(matrix(parent)).inverse()
                delta = rotated*inverse-current*inverse
                from .layer_edit import include_channels
                include_channels(layer,collar_plugs)
                for plug, value, change in zip(collar_plugs, row['values'][len(plugs):], delta):
                    write(plug, value+change)

            hand = row['hand']
            shoulder = point(matrix(arm['joints'][0]))
            reach = row['span']-.10*unit
            lateral = math.hypot(shoulder.x-hand.x, shoulder.z-hand.z)
            gap = math.inf
            if lateral < reach:
                rise = math.sqrt(reach*reach-lateral*lateral)
                desired = row['reference'][-1].copy()
                desired[13] = min(shoulder.y+rise, max(shoulder.y-rise, hand.y-drop))
                evaluated = [matrix(joint) for joint in arm['joints']]
                try:
                    goals = chain_targets(arm, desired, [*evaluated, evaluated[-1]])
                    gap = solve(plugs, goals, tolerance=.004, iterations=65, strict=False, writer=write)
                except ValueError:
                    pass
            actual = heights(skin)
            feet = heights(soles)
            surface = row['surface']
            if ((gap is not None and gap > .004) or actual['hand'] < min(floor-.25*unit, base['hand'])
                    or actual[surface] > base[surface]+.15*unit
                    or any(abs(feet[name]-height) > .015*unit for name, height in before_feet.items())):
                for plug, value in zip(plugs+collar_plugs, row['values']):
                    write(plug, value)
                continue
            report.append(dict(frame=time, side=side, support=surface if row['contact'] else 'transition',
                               before_cm=(base[surface]-floor)/unit, after_cm=(actual[surface]-floor)/unit,
                               collar_angle_deg=math.degrees(max(0., reach_angle))))
    return {'samples': report} if report else {}
