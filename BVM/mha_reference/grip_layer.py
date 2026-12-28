"""Apply an editable finger-only override to a selected interval of a Body take.

Read the target's existing calibration. Solve one pose on the real chain, then
animate only its layer weight. No file access or body re-transfer is required.
"""
import json
import math
from . import body_hands
from .evaluation import synchronous

GRIPS = ('grip', 'wide', 'trigger', 'open')
SIDES = ('r', 'l', 'both')
MISSING = 'Для хвата нужны контролы всех пяти пальцев. Проверьте профиль персонажа.'
UNSAFE = 'Калибровка слоя не соответствует персонажу. Заново подключите риг и перенесите захват.'
CONTACT = 'На этом слое есть опора на кисти. Сохраните опору и правьте пальцы вручную.'


def limits(record):
    """Protect A/B poses. Weight must remain zero on the boundary poses."""
    if record.get('mode') == 'poses' or not record.get('edit'):
        raise ValueError('Выберите слой движения BVM.')
    if record.get('supporting_hands') or record.get('palm_support') or record.get('fingertip_support'):
        raise ValueError(CONTACT)
    margin = int(bool(record['edit'].get('between')))
    lo, hi = record['start'] + margin, record['end'] - margin
    if lo > hi or int(lo) != lo or int(hi) != hi:
        raise ValueError('Между крайними позами нет свободного кадра.')
    return int(lo), int(hi)


def hand_summary(record):
    """Describe the underlying motion layer independently of later finger edits."""
    reports = (record.get('pose_consistency') or {}).get('fingers')
    if not isinstance(reports,dict):
        return ''
    roles = set(record.get('roles') or ())
    def label(side):
        report = reports.get(side) or {}
        if not report and not any(d.lower()+str(i)+'.'+side in roles
                                  for d in body_hands.DIGITS for i in (1,2,3)):
            return 'Без ключей'
        mode = report.get('mode')
        if mode == 'auto' and report.get('samples'):
            return 'По видео'
        return {'grip':'Рукоять','trigger':'С курком','wide':'Широкий'}.get(mode,'Без уточнения')
    return 'На слое движения    ·    Л — %s    ·    П — %s'%(label('l'),label('r'))


def unavailable(layer, record, c, target=None):
    try:
        limits(record)
    except ValueError as exc:
        return str(exc)
    if c.getAttr(layer+'.lock'):
        return 'Сначала разблокируйте слой захвата.'
    if c.getAttr(layer+'.mute'):
        return 'Включите слой движения перед созданием хвата.'
    if target and max(body_hands.mapping_counts(target)) < 15:
        return MISSING
    return ''


def selection(record, highlighted):
    """Maya highlights use an exclusive end. Do not widen an empty overlap."""
    lo, hi = limits(record)
    if not highlighted:
        return lo, hi
    a, b = highlighted
    begin, end = max(lo, math.ceil(a)), min(hi, math.ceil(b)-1)
    if begin > end:
        raise ValueError('Выделенный отрезок находится за пределами слоя.')
    return begin, end


def checked(record, side, mode, start, end, fade):
    lo, hi = limits(record)
    if side not in SIDES or mode not in GRIPS:
        raise ValueError('Неизвестный режим хвата.')
    if (any(type(x) is not int for x in (start, end, fade)) or not lo <= start <= end <= hi
            or not 0 <= fade <= min(120, (end-start)//2)):
        raise ValueError('Проверьте отрезок хвата и длительность перехода.')
    return ('r', 'l') if side == 'both' else (side,)


def _pose(layer, record, target, c):
    """Only trust calibration metadata owned by this exact local layer."""
    from .rig_bridge import layer_root, target_exists
    if (not target_exists(target) or not record.get('target_uuid')
            or layer_root(layer,record) != target['root']
            or record['target_uuid'] != target['uuid'] or c.referenceQuery(layer,isNodeReferenced=True)):
        raise ValueError(UNSAFE)
    uid = record.get('pose_uuid')
    nodes = c.ls(uid,long=True) if isinstance(uid,str) and len(uid)==36 else []
    if len(nodes or []) != 1:
        raise ValueError(UNSAFE)
    node = nodes[0]
    if (c.nodeType(node) != 'network' or c.ls(node,uuid=True) != [uid]
            or c.referenceQuery(node,isNodeReferenced=True) or not c.objExists(node+'.mhaReferenceOwner')
            or c.ls(layer,uuid=True) != [c.getAttr(node+'.mhaReferenceOwner')]
            or not c.objExists(node+'.mhaCalibrationData')):
        raise ValueError(UNSAFE)
    return json.loads(c.getAttr(node+'.mhaCalibrationData'))['target']


def _rot(values, om):
    return om.MTransformationMatrix(om.MMatrix(values)).rotation(asQuaternion=True).asMatrix()


def _hand_pose(target, pose, side, mode, om):
    """Convert the calibrated target hand to the same palm basis as Body."""
    parts, ids, rest = [], {}, []
    prefix = 'RightHand' if side == 'r' else 'LeftHand'
    tp = pose['transforms']

    def append(name, matrix):
        ids[prefix+name] = len(rest)
        rest.append(list(matrix))

    def joint(name, role, control=True):
        entry = target['entries'].get(role+'.'+side) or {}
        node, ctrl = entry.get('source'), entry.get('target')
        if not node or (control and not ctrl):
            raise ValueError(MISSING)
        if node not in tp or (control and ctrl not in tp):
            raise ValueError(UNSAFE)
        if control:
            parts.append((len(rest),ctrl,node))
        append(name,tp[node]['matrix'])
        return node

    wrist = joint('', 'hand', False)
    for digit in body_hands.DIGITS:
        first = 1 if digit=='Thumb' else 2
        if first == 2:
            role = digit.lower()+'_metacarpal'
            if (target['entries'].get(role+'.'+side) or {}).get('target'):
                joint(digit+'1',role)
            else:
                # Optional metacarpal, with no driven channel.
                append(digit+'1',rest[0])
        for i in range(3):
            joint(digit+str(i+first),digit.lower()+str(i+1))
        # For terminal joints infer the tip in the parent bone basis.
        prev, last = rest[-2:]
        vec = om.MVector(*last[12:15]) - om.MVector(*prev[12:15])
        if vec.length() < 1.e-6:
            raise ValueError(MISSING)
        tip = om.MVector(*last[12:15]) + vec * _rot(prev,om).inverse() * _rot(last,om)
        append(digit+'End',last[:12]+list(tip)+[1.])
    axis = om.MVector(*rest[ids[prefix+'Index2']][12:15])-om.MVector(*rest[ids[prefix+'Pinky2']][12:15])
    mid = om.MVector(*rest[ids[prefix+'Middle2']][12:15])-om.MVector(*rest[0][12:15])
    if (axis.normal() ^ mid.normal()).length() < .35:
        raise ValueError(MISSING)
    row = [m[:] for m in rest]
    body_hands._digits(row,rest,ids,prefix,mode,None,om)
    # Retarget takes a world-space change from the target calibration.
    return wrist, [(ctrl,node,_rot(rest[i],om).inverse()*_rot(row[i],om))
                   for i,ctrl,node in parts]


def _prepare_undo(target, plans, c):
    """Make the last undo item refresh the reconnected rotation blends.

    Maya 2025 can reconnect a rotation blend after undoing an override yet
    keep its cached output fixed until the next layer-weight change. A
    reversible state change *before* insertion dirties just those outputs
    on Undo. Never change a driven, locked or referenced blend node.
    """
    controls = set()
    for wrist, parts in plans:
        for ctrl,node,_ in parts:
            if (ctrl in controls or ctrl == wrist or not ctrl.startswith(target['root']+'|')
                    or not c.objExists(ctrl) or not c.objExists(node)):
                raise ValueError(UNSAFE)
            controls.add(ctrl)
    inputs = [ctrl+'.rotate'+axis for ctrl in controls for axis in 'XYZ']
    incoming = c.listConnections(inputs,source=True,destination=False) or []
    states = []
    for node in sorted(set(incoming)):
        if not c.nodeType(node).startswith('animBlendNode'):
            continue
        plug = node+'.nodeState'
        if (c.referenceQuery(node,isNodeReferenced=True) or c.lockNode(node,q=True,lock=True)[0]
                or c.getAttr(plug)!=0 or not c.getAttr(plug,settable=True)
                or c.listConnections(plug,source=True,destination=False)):
            raise ValueError('Не удалось подготовить отмену для каналов пальцев. Проверьте существующие слои анимации.')
        states.append(plug)
    for plug in states:
        c.setAttr(plug,1)
        c.setAttr(plug,0)
    return controls


def _solve(pose, plans, frame, om, c):
    """Solve in the current wrist frame. Never key a wrist, IK switch or root."""
    from .rig_bridge import _require_adapter
    adapter = _require_adapter()
    c.currentTime(frame,update=True)
    transforms = {}
    pairs = []
    drivers = []
    try:
        for wrist, parts in plans:
            travel = _rot(pose['transforms'][wrist]['matrix'],om).inverse()
            travel *= _rot(c.xform(wrist,q=True,ws=True,m=True),om)
            for ctrl,_,delta in parts:
                driver = c.createNode('transform',name='BVM_GripPose#',skipSelect=True)
                driver = c.ls(driver,long=True)[0]
                drivers.append(driver)
                c.xform(driver,ws=True,matrix=list(delta*travel))
                transforms[driver] = dict(position=[0.,0.,0.],rotation=[0.,0.,0.])
                pairs.append(dict(source=driver,target=ctrl,rotation=True,translation=False))
        ref = dict(source=dict(transforms=transforms),target=pose)
        result = adapter.transfer(pairs,frame,frame,frame,layered=True,reference_pose=ref)
        layer = result['layer']
        # This is a standalone Maya finger layer. Do not retain the temporary
        # retarget mapping, which points at drivers that will now disappear.
        if c.objExists(layer+'.mhaRetargetData'):
            c.deleteAttr(layer+'.mhaRetargetData')
        return layer
    finally:
        if drivers:
            c.delete(drivers)


@synchronous
def add(layer, target, side, mode, start, end, fade):
    import maya.api.OpenMaya as om
    import maya.cmds as c
    from .adapter import operation_transaction
    from . import layer_edit
    if not c.objExists(layer+'.mhaReferenceData') or c.nodeType(layer)!='animLayer':
        raise ValueError('Выберите слой движения BVM.')
    record = json.loads(c.getAttr(layer+'.mhaReferenceData'))
    sides = checked(record,side,mode,start,end,fade)
    # Maya can retime the scene when its time unit changes. The stored clip
    # boundaries and the highlight must refer to the same frames.
    fps = om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
    if abs(record.get('scene_fps',fps)-fps) > .001:
        raise ValueError('Частота кадров Maya изменилась. Верните %g кадр/с перед правкой хвата.'%record['scene_fps'])
    blocked = unavailable(layer,record,c)
    if blocked:
        raise ValueError(blocked)
    pose = _pose(layer,record,target,c)
    plans = [_hand_pose(target,pose,s,mode,om) for s in sides]
    frame = (start+end)//2
    with operation_transaction('BVM Grip',ensure_undo=True,restore_layers=True,suspend_viewport=True):
        controls = _prepare_undo(target,plans,c)
        grip = _solve(pose,plans,frame,om,c)
        grip = c.rename(grip,'BVM_Grip_'+side.upper()+'_'+mode+'_#')
        # A finger edit follows its take's native mute/solo and weight. Maya
        # keeps child animation editable, and BVM refuses to delete a parent
        # with edits below it.
        # Blend rotations By Layer. Per-component interpolation can take the
        # long way between two equivalent Euler branches on mirrored hands.
        c.setAttr(grip+'.rotationAccumulationMode',1)
        c.animLayer(grip,edit=True,parent=layer)
        if grip not in (c.animLayer(layer,query=True,children=True) or []):
            raise ValueError('Не удалось привязать хват к слою движения.')
        plug = grip+'.weight'
        for i in (start-1,end+1):
            c.setKeyframe(plug,time=i,value=0.,inTangentType='linear',outTangentType='step')
        layer_edit._write_envelope(grip,start,end,dict(fade_in=fade,fade_out=fade,weight=100))
        curves = c.animLayer(grip,q=True,animCurves=True) or []
        if len(curves) != len(controls)*3:
            raise ValueError('Maya не подтвердила ключи пальцев. Изменения отменены.')
        for t,value in ((start-1,0.),(frame,1.),(end+1,0.)):
            if abs(c.getAttr(plug,time=t)-value)>1.e-5:
                raise ValueError('Maya не подтвердила ключи веса слоя.')
    return grip
