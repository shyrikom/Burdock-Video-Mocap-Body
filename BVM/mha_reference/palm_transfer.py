"""Preserve captured hand support on the evaluated mesh of a retargeted rig."""
import math

from .leg_pose import targets as chain_targets
from .sole_surface import heights, weighted_regions


def support_weights(intervals, start, end, source_first, source_fps, maya_fps):
    weights = {}
    for frame in range(start, end + 1):
        source = source_first + (frame - start) * source_fps / maya_fps
        for item in intervals:
            lo, hi = item['start'], item['end']
            distance = max(lo - source, 0., source - hi)
            blend = max(0., 1. - distance / (source_fps * .10))
            if blend:
                key = (frame, item['side'])
                weights[key] = max(weights.get(key, 0.), blend * blend * (3. - 2. * blend))
    return weights


def bounded_drop(drop, limits, first, last, max_step):
    path = {i: min(limits.get(i, 0.), (drop.get(i-1, 0.) + 2*drop.get(i, 0.) + drop.get(i+1, 0.)) / 4)
            for i in range(first, last + 1)}
    for step, frames in ((1, range(first, last + 1)), (-1, range(last, first - 1, -1))):
        for frame in frames:
            path[frame] = min(path[frame], path.get(frame - step, 0.) + max_step)
    return path


def apply(layer, target, pairs, data, meta, start, end, fps, soles, floor, cancelled):
    intervals = meta.get('palm_contacts')
    states = data.get('states')
    if not intervals or not states or not soles or floor is None or end <= start:
        return {}
    from maya import cmds
    import maya.api.OpenMaya as om
    from .adapter import solve

    def check():
        if cancelled():
            raise ValueError('Перенос отменён.')

    def writable(plugs):
        return all(cmds.getAttr(plug, keyable=True) and not cmds.getAttr(plug, lock=True) for plug in plugs)

    def point(matrix):
        return om.MVector(*list(matrix)[12:15])

    def matrix(node):
        return cmds.xform(node, q=True, ws=True, matrix=True)

    unit = om.MDistance(1, om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    weights = support_weights(intervals, start, end, meta['source_frames'][0], data['fps'], fps)
    turns = support_weights([item for item in intervals if not item.get('keep_wrist_orientation')],
                            start, end, meta['source_frames'][0], data['fps'], fps)
    root_weights = support_weights([item for item in intervals if not item.get('keep_root_height')],
                                   start, end, meta['source_frames'][0], data['fps'], fps)
    groups, arms = {}, {}
    for side in 'lr':
        if not any(key[1] == side for key in weights):
            continue
        arm = target['limbs'].get('arm.' + side)
        if not arm:
            continue
        plugs = [ctrl + '.rotate' + axis for ctrl in arm['controls'] for axis in 'XYZ']
        if not writable(plugs):
            continue
        wrist = arm['joints'][-1]
        groups[side] = {wrist, *(cmds.listRelatives(wrist, ad=True, type='joint', fullPath=True) or [])}
        knuckles = [target['entries'].get(digit + '1.' + side, {}).get('source')
                    for digit in ('middle', 'index', 'pinky')]
        arms[side] = (dict(arm, point=wrist), plugs, knuckles)
    hand_regions = weighted_regions(groups)
    patches = {side: [] for side in arms}
    for shape, ids in hand_regions:
        fn = om.MFnMesh(om.MSelectionList().add(shape).getDagPath(0))
        for side, vertices in ids.items():
            patches[side].append((fn, vertices))
    if not any(patches.values()):
        return {}

    pelvis = next((pair['target'] for pair in pairs if pair.get('translation')
                   and pair['role'] in ('pelvis', 'pelvis.position')), None)
    root_plugs = [pelvis + '.translate' + axis for axis in 'XYZ'] if pelvis else []
    move_root = bool(root_plugs and writable(root_plugs))
    requests, drop, root_limit = {}, {}, {}
    arm_span = 0.
    for frame in sorted({key[0] for key in weights}):
        check()
        cmds.currentTime(frame, update=True)
        span = 0.
        for side, (arm, plugs, knuckles) in arms.items():
            weight = weights.get((frame, side), 0.)
            if not weight or not patches[side]:
                continue
            reference = [matrix(node) for node in arm['joints']]
            shoulder, elbow, wrist = map(point, reference)
            lengths = (shoulder - elbow).length(), (elbow - wrist).length()
            if min(lengths) < unit:
                continue
            total = sum(lengths)
            span = max(span, total)
            turn = om.MQuaternion()
            turn_weight = turns.get((frame, side), 0.)
            if turn_weight and all(knuckles):
                middle, index, pinky = [point(matrix(node)) for node in knuckles]
                normal = (middle - wrist) ^ (index - pinky)
                if normal.length() > 1e-8:
                    vertical = om.MVector(0., 1. if normal.y >= 0 else -1., 0.)
                    angle = normal.angle(vertical)
                    if angle > 1e-7:
                        swing = om.MQuaternion(normal.normal(), vertical)
                        turn = om.MQuaternion.slerp(turn, swing, turn_weight * min(1., math.radians(22.) / angle))
            vertices_from_wrist = []
            for fn, vertices in patches[side]:
                points = fn.getPoints(om.MSpace.kWorld)
                for vertex in vertices:
                    raw = om.MVector(points[vertex].x, points[vertex].y, points[vertex].z) * unit
                    vertices_from_wrist.append(raw - wrist)
            lowest = wrist.y + min(vertex.rotateBy(turn).y for vertex in vertices_from_wrist)
            goal_y = wrist.y + weight * max(-.32 * total, min(.15 * total, floor + .35 * unit - lowest))
            distance_xz = math.hypot(wrist.x - shoulder.x, wrist.z - shoulder.z)
            reach = math.sqrt(max(0., (total - .08 * unit)**2 - distance_xz**2))
            if (frame, side) in root_weights:
                drop[frame] = max(drop.get(frame, 0.), shoulder.y - reach - goal_y)
            requests[frame, side] = (arm, plugs, reference, turn, weight, lengths, vertices_from_wrist)
        arm_span = max(arm_span, span)
        i = round((frame-start) * data['fps'] / fps)
        radius = max(1, math.ceil(data['fps'] / fps))
        safe = all(row == [0, 0] for row in states[max(0, i-radius):i+radius+1])
        if move_root and safe and frame in drop:
            surfaces = heights(soles)
            if len(surfaces) == 2:
                root_limit[frame] = max(0., min(.18*span, min(surfaces.values()) - floor - .18*span))

    corrections = []
    if move_root and drop:
        from .palm_support_root import lower
        corrections = lower(layer, pelvis, root_plugs, target, drop, start, end, data['fps'], fps,
                            states, soles, floor, arm_span, unit, check)
    support_samples = len(corrections)
    root_path = {} if corrections else bounded_drop(drop, root_limit, start, end, .055 * arm_span * 24 / fps)
    residual = []
    for frame in sorted({key[0] for key in requests}):
        check()
        cmds.currentTime(frame, update=True)

        def write(plug, value):
            cmds.setKeyframe(plug, time=frame, value=value, animLayer=layer,
                             inTangentType='linear', outTangentType='linear')
            cmds.currentTime(frame, update=True)

        body_drop = root_path.get(frame, 0.)
        if body_drop > .03 * unit:
            before = [cmds.getAttr(plug) for plug in root_plugs]
            goal = matrix(pelvis)
            goal[13] -= body_drop
            gap = solve(root_plugs, {pelvis: goal}, position_only=True,
                        tolerance=.002*unit, iterations=15, strict=False, writer=write)
            if gap is not None and gap > .002*unit:
                for plug, value in zip(root_plugs, before):
                    write(plug, value)
            else:
                corrections.append(body_drop / unit)
        for side in 'lr':
            request = requests.get((frame, side))
            if not request:
                continue
            arm, plugs, reference, turn, weight, (upper, lower), vertices = request
            shoulder = point(matrix(arm['joints'][0]))
            wrist = point(reference[-1])
            distance_xz = math.hypot(wrist.x-shoulder.x, wrist.z-shoulder.z)
            maximum = upper + lower - .08 * unit
            if distance_xz >= maximum:
                continue
            reach = math.sqrt(maximum*maximum - distance_xz*distance_xz)

            def height_goal(rotation):
                low = min(v.rotateBy(rotation).y for v in vertices)
                desired = wrist.y + weight * max(-.32*(upper+lower),
                                                  min(.15*(upper+lower), floor + .35*unit - wrist.y - low))
                limited = min(shoulder.y + reach, max(shoulder.y - reach, desired))
                return desired, limited, limited + low

            goal_y, height, predicted = height_goal(turn)
            identity = om.MQuaternion()
            best_unturned = height_goal(identity)[2]
            base_low = wrist.y + min(vertex.y for vertex in vertices)
            acceptable = min(base_low, best_unturned + .012*(upper+lower))
            if base_low > floor and predicted > acceptable:
                lo, hi = 0., 1.
                for _ in range(7):
                    mix = (lo + hi) / 2
                    estimate = height_goal(om.MQuaternion.slerp(identity, turn, mix))[2]
                    if estimate <= acceptable:
                        lo = mix
                    else:
                        hi = mix
                turn = om.MQuaternion.slerp(identity, turn, lo)
                goal_y, height, _ = height_goal(turn)
            posed = om.MTransformationMatrix(om.MMatrix(reference[-1]))
            posed.setTranslation(om.MVector(), om.MSpace.kTransform)
            posed = om.MTransformationMatrix(posed.asMatrix() * turn.asMatrix())
            posed.setTranslation(om.MVector(wrist.x, height, wrist.z), om.MSpace.kTransform)
            before = [cmds.getAttr(plug) for plug in plugs]
            try:
                goals = chain_targets(arm, list(posed.asMatrix()), [*reference, reference[-1]])
                gap = solve(plugs, goals, tolerance=.003, iterations=75, strict=False, writer=write)
            except ValueError:
                gap = math.inf
            if gap is not None and gap > .003:
                for plug, value in zip(plugs, before):
                    write(plug, value)
            else:
                residual.append(dict(frame=frame, side=side, reach_gap_cm=abs(height-goal_y)/unit))
    return dict(samples=residual, max_pelvis_drop_cm=max(corrections, default=0.),
                pelvis_with_foot_targets=support_samples)
