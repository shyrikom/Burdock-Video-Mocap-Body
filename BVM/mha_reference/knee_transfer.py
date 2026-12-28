"""Match a confirmed knee contact on the evaluated target skin."""

import math

from .contact_track import inside, maya_sample_times
from .leg_pose import targets
from .sole_surface import heights, weighted_regions


def angle_path(rows, fps):
    """Choose the least distracting swivel of the knee about the fixed leg."""
    if not rows:
        return []
    cost = [option[1] for option in rows[0]['options']]
    history = []
    for before, after in zip(rows, rows[1:]):
        step = math.radians(130.) * (after['time']-before['time']) / fps
        parents, current = [], []
        for angle, error in after['options']:
            parent = min(range(len(cost)), key=lambda i: cost[i] + .12 * (
                (angle-before['options'][i][0])/step)**2)
            parents.append(parent)
            current.append(error + cost[parent] + .12 * ((angle-before['options'][parent][0])/step)**2)
        cost = current
        history.append(parents)
    index = min(range(len(cost)), key=cost.__getitem__)
    chosen = [index]
    for parents in reversed(history):
        index = parents[index]
        chosen.append(index)
    return [row['options'][i][0] for row, i in zip(rows, reversed(chosen))]


def apply(layer, target, meta, start, end, fps, source_fps, soles, floor, cancelled,
          pelvis=None, data=None, mapping=None):
    intervals = meta.get('knee_contacts')
    frames = meta.get('source_frames')
    if not intervals or not frames or not soles or floor is None or end <= start:
        return {}

    from maya import cmds
    import maya.api.OpenMaya as om
    from .adapter import solve

    def matrix(node):
        return cmds.xform(node, q=True, ws=True, matrix=True)

    def point(m):
        return om.MVector(*m[12:15])

    def check():
        if cancelled():
            raise ValueError('Перенос отменён.')

    def leg_joints(root):
        return {root, *(cmds.listRelatives(root, ad=True, type='joint', fullPath=True) or [])}

    legs, groups = {}, {}
    for side in 'lr':
        limb = target['limbs'].get('leg.'+side)
        if not limb or not any(item['side'] == side for item in intervals):
            continue
        plugs = [node+'.rotate'+axis for node in limb['controls'] for axis in 'XYZ']
        if not all(cmds.getAttr(plug, keyable=True) and not cmds.getAttr(plug, lock=True)
                   and cmds.animLayer(layer, query=True, findCurveForPlug=plug) for plug in plugs):
            continue
        hip, _, foot = limb['joints']
        legs[side] = limb, plugs
        groups[side] = leg_joints(hip)-leg_joints(foot)
    if not legs:
        return {}
    skin = {side: [] for side in legs}
    for shape, sides in weighted_regions(groups):
        mesh = om.MFnMesh(om.MSelectionList().add(shape).getDagPath(0))
        for side, ids in sides.items():
            skin[side].append((mesh, ids))
    unit = om.MDistance(1, om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    contact_height = floor + .08*unit
    from .knee_settle import fit
    done, report = fit(layer, target, meta, start, end, fps, source_fps, soles, floor,
                       cancelled, skin, unit, pelvis, data, mapping)
    intervals = [item for item in intervals if item not in done]
    for side, (limb, plugs) in legs.items():
        if not skin[side]:
            continue
        rows = []
        fade_seconds = .12
        for time in maya_sample_times(intervals, side, frames[0], start, end, source_fps, fps, fade_seconds):
            check()
            cmds.currentTime(time, update=True)
            ref = [matrix(node) for node in limb['joints']]
            hip, knee, foot = map(point, ref)
            axis = (foot-hip).normal()
            span = (knee-hip).length()+(foot-knee).length()
            if span < unit:
                continue
            other = target['limbs'].get('leg.'+('r' if side == 'l' else 'l'))
            other_knee = point(matrix(other['joints'][1])) if other else None
            patches, vertices = [], []
            for mesh, ids in skin[side]:
                points = mesh.getPoints(om.MSpace.kWorld)
                near = []
                for vertex in ids:
                    v = points[vertex]
                    world = om.MVector(v.x, v.y, v.z)*unit
                    if (world-knee).length() <= .16*span:
                        near.append(vertex)
                        vertices.append(world)
                if near:
                    patches.append((mesh, near))
            if not vertices:
                continue
            source = frames[0]+(time-start)*source_fps/fps
            contact = inside(source, intervals, side)
            distance = min(max(item['start']-source, source-item['end'], 0.) for item in intervals
                           if item['side'] == side)
            strength = max(0., 1.-distance/(fade_seconds*source_fps))
            strength = strength*strength*(3.-2.*strength)
            base = min(v.y for v in vertices)
            requested = base+strength*(contact_height-base)
            limit = math.radians(24.)*strength
            angles = [limit*i/12 for i in range(-12, 13)] if limit > 1.e-7 else [0.]
            options = []
            for angle in angles:
                turn = om.MQuaternion(angle, axis)
                aimed = hip+(knee-hip).rotateBy(turn)
                if (other_knee is not None and angle and
                        (aimed-other_knee).length() < min(.13*span, (knee-other_knee).length()-.10*unit)):
                    continue
                fitted = hip.y+min((vertex-hip).rotateBy(turn).y for vertex in vertices)
                error = ((fitted-requested)/(.24*unit))**2+.20*(angle/math.radians(9.))**2
                options.append((angle, error))
            rows.append(dict(time=time, ref=ref, base=base, requested=requested, contact=contact,
                             options=options, patches=patches, goal=matrix(limb['point']),
                             foot_heights=heights(soles), channels=[cmds.getAttr(plug) for plug in plugs]))

        path = angle_path(rows, fps)
        if not any(abs(angle) >= math.radians(.1) for angle in path):
            continue
        for row, angle in zip(rows, path):
            check()
            time = row['time']
            cmds.currentTime(time, update=True)
            ref, goal = row['ref'], row['goal']

            def write(plug, value):
                cmds.setKeyframe(plug, time=time, value=value, animLayer=layer,
                                 inTangentType='linear', outTangentType='linear')
                cmds.currentTime(time, update=True)

            accepted = False
            for fraction in (1., .6, .3):
                swivel = angle*fraction
                if abs(swivel) < math.radians(.1):
                    break
                try:
                    desired = targets(limb, goal, [*ref, goal], swivel=swivel)
                    gap = solve(plugs, desired, iterations=36, tolerance=.002, strict=False, writer=write)
                except ValueError:
                    break
                if gap is not None and gap > .002:
                    continue
                evaluated = [(mesh.getPoints(om.MSpace.kWorld), ids) for mesh, ids in row['patches']]
                actual = min(points[vertex].y*unit for points, ids in evaluated for vertex in ids)
                after_feet = heights(soles)
                if (actual >= min(floor-.12*unit, row['base'])-.02*unit
                        and abs(actual-row['requested']) < abs(row['base']-row['requested'])
                        and all(abs(after_feet[key]-value) <= .025*unit
                                for key, value in row['foot_heights'].items())):
                    report.append(dict(frame=time, side=side, contact=row['contact'],
                                       before_mm=10*(row['base']-floor)/unit, after_mm=10*(actual-floor)/unit,
                                       swivel_deg=math.degrees(swivel)))
                    accepted = True
                    break
            if not accepted:
                for plug, value in zip(plugs, row['channels']):
                    write(plug, value)
    return {'samples': report} if report else {}
