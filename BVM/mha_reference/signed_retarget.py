"""Reference transfer into mirrored or locally scaled FK spaces.

Keep the handedness of the rest basis until we solve for the *local* proper
rotation. No Euler decomposition of a reflected world matrix, parenting,
freezing, constraint edits or changes to the Workbench adapter.
"""
import json
import math

_BASIS_TOL = 1.e-5  # strict check used by the bundled adapter
# Skin exports can round the scale of a parent and its compensating child
# independently. Cap that residual at the same precision as a solved axis.
_SOLVE_TOL = 2.e-5
_AXES = (0, 4, 8)
_ROTATE = ('rotateX', 'rotateY', 'rotateZ')
_TRANSLATE = ('translateX', 'translateY', 'translateZ')


class SpaceError(ValueError):
    """A stable reason and anatomical role, separate from the local node path."""

    def __init__(self, code, role, node, frame=None):
        from .localization import tr
        self.code = code
        self.role = role
        self.frame = frame
        message = {
            'singular': 'Нулевой или неверный масштаб. Проверьте масштаб группы рига.',
            'shear': 'Перекос осей. Выберите FK-контрол без деформации или настройте профиль.',
            'nonuniform': 'Разный масштаб по осям. Выберите FK-контрол с равномерным масштабом.',
            'parity': 'Отражение меняется во время движения. Проверьте ключи масштаба.',
            'unstable': 'Контрол не удерживает заданную позу. Проверьте связи и переключатели FK.',
        }[code]
        details = [role, node.rsplit('|', 1)[-1]]
        if frame is not None:
            details.append(tr('Кадр') + ' ' + str(frame))
        super().__init__(tr(message) + ' ' + ' · '.join(v for v in details if v))


def basis(matrix, role='', node='', frame=None, local_scale=None):
    """Return unit axes and parity for a finite Maya row matrix.

    A local scale before the channel rotation can be divided out exactly.
    Never treat arbitrary world stretch or shear as a local scale.
    """
    if len(matrix) != 16 or not all(math.isfinite(v) for v in matrix):
        raise SpaceError('singular', role, node, frame)
    a, b, c = [matrix[i:i + 3] for i in _AXES]

    def dot(x, y):
        return sum(i*j for i, j in zip(x, y))

    sizes = [math.sqrt(dot(x, x)) for x in (a, b, c)]
    if min(sizes) < 1.e-8 or not all(map(math.isfinite, sizes)):
        raise SpaceError('singular', role, node, frame)
    x, y, z = [[v/s for v in row] for row, s in zip((a, b, c), sizes)]
    tolerance = _SOLVE_TOL if local_scale is not None else _BASIS_TOL
    if max(abs(dot(x, y)), abs(dot(x, z)), abs(dot(y, z))) > tolerance:
        raise SpaceError('shear', role, node, frame)
    if local_scale is not None:
        if len(local_scale) != 3 or any(not math.isfinite(s) or abs(s) < 1.e-8 for s in local_scale):
            raise SpaceError('singular', role, node, frame)
        sizes = [length / abs(s) for length, s in zip(sizes, local_scale)]
    if max(sizes) - min(sizes) > max(sizes)*tolerance:
        raise SpaceError('nonuniform', role, node, frame)
    cross = (x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0])
    return x + [0.] + y + [0.] + z + [0., 0., 0., 0., 1.], (-1 if dot(cross, z) < 0 else 1)


def check(node, role, matrix=None):
    """Return whether this control needs the signed solver."""
    import maya.cmds as cmds
    if matrix is None:
        matrix = cmds.xform(node, q=True, ws=True, matrix=True)
    scale = cmds.getAttr(node+'.scale')[0]
    if any(abs(v) > _BASIS_TOL for v in cmds.getAttr(node+'.shear')[0]):
        raise SpaceError('shear', role, node)
    _, sign = basis(matrix, role, node, local_scale=scale)
    # Also consider the raw basis since that is what the stock adapter
    # validates. A legal local scale can exceed its uniformity tolerance.
    if sign < 0 or any(s < 0 for s in scale):
        return True
    try:
        basis(matrix, role, node)
    except SpaceError:
        return True
    return False


def _rotation(om, axes, desired, scale, angles, order):
    # Maya uses row vectors. W = A R B where A is the local signed scale,
    # R the channel rotation, and B includes jointOrient, segment scale
    # compensation, offsetParentMatrix and the entire live parent space.
    # The same B applies to the requested world basis D. Eliminating it
    # gives R' = inverse(A) D inverse(W) A R. The two reflections cancel.
    current = om.MEulerRotation(*angles, order)
    # The row normalization in basis() removed magnitudes from A.
    scale = [math.copysign(1., s) for s in scale]
    local = om.MMatrix([scale[0], 0, 0, 0, 0, scale[1], 0, 0,
                        0, 0, scale[2], 0, 0, 0, 0, 1])
    solved = local.inverse() * desired * axes.inverse() * local * current.asMatrix()
    result = om.MEulerRotation.decompose(solved, order)
    return result.closestSolution(current)


def _prepare(om, cmds, rows, pairs, pose):
    by_target = {pair['target']: pair.get('role', '') for pair in pairs}
    for row in rows:
        node = row['target']
        src = pose['source']['transforms'][row['source']]
        dst = pose['target']['transforms'][node]
        role = by_target.get(node, '')
        scale = cmds.getAttr(node + '.scale')[0]
        base, sign = basis(dst['matrix'], role, node, local_scale=scale)
        ref, source_sign = basis(src['matrix'], role, row['source'])
        if source_sign != 1:
            raise SpaceError('parity', role, row['source'])
        if any(abs(v) > _BASIS_TOL for v in cmds.getAttr(node + '.shear')[0]):
            raise SpaceError('shear', role, node)
        row.update(role=role, sign=sign, offset=om.MMatrix(base)*om.MMatrix(ref).inverse(),
                   scale=scale, order=cmds.getAttr(node + '.rotateOrder'),
                   source_origin=om.MVector(*src['matrix'][12:15]), origin=om.MVector(*dst['matrix'][12:15]),
                   plugs=tuple(node + '.' + name for name in
                               ((_ROTATE if 'rx' in row['attrs'] else ()) +
                                (_TRANSLATE if 'tx' in row['attrs'] else ()))))


def _bake(om, cmds, rows, layer, start, end, motion_scale, cancel):
    from .adapter import RigError
    factor = math.pi/180 if cmds.currentUnit(q=True, angle=True) == 'deg' else 1.
    # xform(matrix=True) is in centimetres even when translate channels use metres.
    cm = om.MDistance(1, om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    previous = {}

    def write(plug, value):
        if not math.isfinite(value) or cmds.setKeyframe(
                plug, time=frame, value=value, animLayer=layer,
                inTangentType='linear', outTangentType='linear') != 1:
            raise RigError('Could not key ' + plug)

    def current(row):
        node = row['target']
        world = cmds.xform(node, q=True, ws=True, matrix=True)
        axes, sign = basis(world, row['role'], node, frame, row['scale'])
        if sign != row['sign']:
            raise SpaceError('parity', row['role'], node, frame)
        return world, om.MMatrix(axes)

    def check_cancel():
        if cancel and cancel():
            raise RigError('Retarget cancelled')

    for frame in range(start, end+1):
        check_cancel()
        cmds.currentTime(frame, update=True)
        for row in rows:
            sample = cmds.xform(row['source'], q=True, ws=True, matrix=True)
            axes, sign = basis(sample, row['role'], row['source'], frame)
            if sign != 1:
                raise SpaceError('parity', row['role'], row['source'], frame)
            row['aim'] = row['offset'] * om.MMatrix(axes)
            delta = om.MVector(*sample[12:15])-row['source_origin']
            row['point'] = row['origin'] + delta*motion_scale
        # FK space switching can link different DAG branches. Only resolve
        # controls whose evaluated orientation or position is still wrong.
        pending = rows
        for _ in range(32):
            for row in pending:
                check_cancel()
                node = row['target']
                world, axes = current(row)
                if 'rx' in row['attrs']:
                    angles = [a*factor for a in cmds.getAttr(node + '.rotate')[0]]
                    rotation = _rotation(om, axes, row['aim'], row['scale'], angles, row['order'])
                    if node in previous:
                        rotation = rotation.closestSolution(previous[node])
                    previous[node] = rotation
                    for attr, a in zip(_ROTATE, (rotation.x, rotation.y, rotation.z)):
                        write(node+'.'+attr, a/factor)
                    cmds.currentTime(frame, update=True)
                if 'tx' in row['attrs']:
                    # Re-read after rotation to include nonzero rotate pivots.
                    world = cmds.xform(node, q=True, ws=True, matrix=True)
                    delta = row['point']-om.MVector(*world[12:15])
                    local = om.MMatrix(cmds.getAttr(node+'.matrix'))
                    delta = delta * om.MMatrix(world).inverse() * local
                    old = cmds.getAttr(node+'.translate')[0]
                    for attr, value, d in zip(_TRANSLATE, old, (delta.x, delta.y, delta.z)):
                        write(node+'.'+attr, value+d*cm)
                    cmds.currentTime(frame, update=True)
            pending = []
            for row in rows:
                world, axes = current(row)
                if (('rx' in row['attrs'] and not axes.isEquivalent(row['aim'], _SOLVE_TOL))
                        or ('tx' in row['attrs'] and
                            (row['point']-om.MVector(*world[12:15])).length() > 1.e-5)):
                    pending.append(row)
            if not pending:
                break
        if pending:
            row = pending[0]
            raise SpaceError('unstable', row['role'], row['target'], frame)


def transfer(source, target, pairs, start, end, motion_scale, pose_node, cancelled):
    """Called inside the BVM transfer transaction after FK calibration."""
    import maya.cmds as cmds
    import maya.api.OpenMaya as om
    from .adapter import (retarget, retarget_pose, writable, edit, require_unwarped)
    require_unwarped()
    rows = retarget.validate(pairs, start, end, start, motion_scale, layered=True)
    pose = retarget_pose.load(pose_node, source, target)
    _prepare(om, cmds, rows, pairs, pose)
    switches = {p['switch'] for p in pairs if p.get('enabled', True) and p.get('switch')}
    writable(list(switches), allow_referenced=True, allow_layers=True)
    plugs = sorted(switches | {p for row in rows for p in row['plugs']})
    static = {p: cmds.getAttr(p) for p in plugs if not cmds.listConnections(p, s=True, d=False)}
    with edit('BVM calibrated FK', suspend_viewport=True):
        layer = cmds.animLayer('MHA_Retarget', override=True)
        for plug in plugs:
            cmds.animLayer(layer, e=True, attribute=plug)
        for plug in sorted(switches):
            for frame in {start, end}:
                cmds.setKeyframe(plug, time=frame, value=0, animLayer=layer,
                                 inTangentType='linear', outTangentType='step')
        _bake(om, cmds, rows, layer, start, end, motion_scale, cancelled)
        for frame, value in ((start-1, 0), (start, 1), (end, 1), (end+1, 0)):
            cmds.setKeyframe(layer+'.weight', time=frame, value=value,
                             inTangentType='linear', outTangentType='step')
        metadata = dict(pairs=pairs, start=start, end=end, calibration=start,
                        target_calibration=start, scale=motion_scale, secondary=False,
                        automatic_pose=True, source_root=source['root'], target_root=target['root'])
        for attr, value in (('mhaRetargetData', metadata), ('mhaRetargetOriginalStatic', static)):
            cmds.addAttr(layer, ln=attr, dt='string')
            cmds.setAttr(layer+'.'+attr, json.dumps(value), type='string')
    count = end-start+1
    return dict(layer=layer, frames=count, targets=len(rows), keys=count*sum(len(r['attrs']) for r in rows),
                contacts=dict(holds=0, before=0., after=0.), mirrored=any(row['sign'] < 0 for row in rows))
