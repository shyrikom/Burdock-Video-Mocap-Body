"""Editable, self-contained joint animation from a saved Body take.

No dependency on the destination rig, skin, Alembic plug-in or source video.
The capture's camera-space Root is not an anatomical bone. Its transform is
baked into Hips so that the exported hierarchy starts at the character.
"""
import gzip
import json
import math
import re
import zlib
from pathlib import Path


def _name(name):
    name = {'Spine1': 'Spine', 'Spine2': 'Spine1', 'Chest': 'Spine2',
            'Neck1': 'Neck', 'Neck2': 'Neck1'}.get(name, name)
    limb = re.fullmatch(r'(Left|Right)(Leg|Shin)', name)
    if limb:
        return limb[1] + ('UpLeg' if limb[2] == 'Leg' else 'Leg')
    digit = re.fullmatch(r'((?:Left|Right)Hand(?:Index|Middle|Ring|Pinky))([1234])', name)
    if digit:
        # First SOMA link is a metacarpal. Keep it out of finger slots 1-3.
        return digit[1] + ('Metacarpal' if digit[2] == '1' else str(int(digit[2])-1))
    return name


def _parent(name):
    central = {'Root': None, 'Hips': 'Root', 'Spine1': 'Hips', 'Spine2': 'Spine1',
               'Chest': 'Spine2', 'Neck1': 'Chest', 'Neck2': 'Neck1', 'Head': 'Neck2',
               'HeadEnd': 'Head', 'Jaw': 'Head', 'LeftEye': 'Head', 'RightEye': 'Head'}
    if name in central:
        return central[name]
    for side in ('Left', 'Right'):
        if not name.startswith(side):
            continue
        part = name[len(side):]
        if part == 'Shoulder':
            return 'Chest'
        if part == 'Leg':
            return 'Hips'
        previous = {'Arm': 'Shoulder', 'ForeArm': 'Arm', 'Hand': 'ForeArm',
                    'Shin': 'Leg', 'Foot': 'Shin', 'ToeBase': 'Foot', 'ToeEnd': 'ToeBase'}
        if part in previous:
            return side + previous[part]
        digit = re.fullmatch(r'Hand(Thumb|Index|Middle|Ring|Pinky)([1234]|End)', part)
        if digit:
            end = 3 if digit[1] == 'Thumb' else 4
            index = end+1 if digit[2] == 'End' else int(digit[2])
            return side+'Hand'+(digit[1]+str(index-1) if index > 1 else '')
    raise ValueError('Unknown joint in capture')


def _matrices(samples, count, joints):
    return (isinstance(samples, list) and len(samples) == count and all(
        isinstance(row, list) and len(row) == joints and all(
            isinstance(m, list) and len(m) == 16 and
            all(type(x) in (int, float) and math.isfinite(x) for x in m) for m in row)
        for row in samples))


def _read(folder):
    from .motion_data import FILENAME, load_motion
    meta = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    names = meta['names']
    frames = meta['source_frames']
    fps = meta['fps']
    if (not isinstance(names, list) or not 1 <= len(names) <= 512 or
            not all(isinstance(v, str) and re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]{0,95}', v)
                    for v in names) or len(set(names)) != len(names) or
            not isinstance(frames, list) or not frames or
            type(fps) not in (float, int) or not 0 < fps < 10000):
        raise ValueError('Invalid skeleton data')
    soma = all(n in names for n in ('Root', 'Hips', 'LeftLeg', 'LeftShin', 'RightLeg', 'RightShin'))
    # Prefer the verified world track. Older results can still be recovered
    # from the local skeleton sample file alone, including without a mesh.
    if soma and (folder/FILENAME).is_file():
        try:
            data = load_motion(folder, folder/FILENAME, meta)
            index = {name: i for i, name in enumerate(names)}
            parents = [index[_parent(name)] if name != 'Root' else -1 for name in names]
            return names, parents, data['world'], data['neutral'], fps, True, True
        except (ValueError, KeyError, OSError):
            pass
    limit = (len(frames)+1)*(len(names)*512+1024)+65536
    with gzip.open(folder/'skeleton.json.gz', 'rb') as stream:
        raw = stream.read(limit+1)
    if len(raw) > limit:
        raise ValueError('Invalid skeleton data')
    data = json.loads(raw)
    if not _matrices(data['matrices'], len(frames), len(names)):
        raise ValueError('Invalid skeleton matrices')
    return names, data['parents'], data['matrices'], None, fps, False, soma


def _curves(node, times, values, om, oma, cmds):
    for channel, attr in enumerate(('translateX', 'translateY', 'translateZ',
                                    'rotateX', 'rotateY', 'rotateZ')):
        samples = [row[channel] for row in values]
        if not all(map(math.isfinite, samples)):
            raise ValueError('Invalid animation data')
        # MFnAnimCurve TL uses centimetres internally, TA uses radians.
        curve = cmds.createNode('animCurveTL' if channel < 3 else 'animCurveTA',
                                name=node+'_'+attr)
        selection = om.MSelectionList()
        selection.add(curve)
        fn = oma.MFnAnimCurve(selection.getDependNode(0))
        fn.addKeys(times, om.MDoubleArray(samples), oma.MFnAnimCurve.kTangentLinear,
                   oma.MFnAnimCurve.kTangentLinear)
        cmds.connectAttr('time1.outTime', curve+'.input')
        cmds.connectAttr(curve+'.output', node+'.'+attr)


def build(folder, start, set_range):
    """Run under mhaReferenceImport, which also owns partial-failure cleanup."""
    import maya.cmds as c
    import maya.api.OpenMaya as om
    import maya.api.OpenMayaAnim as oma
    from .localization import tr
    try:
        names, parents, samples, neutral, fps, world, soma = _read(Path(folder))
        if (len(parents) != len(names) or parents.count(-1) != 1 or
                any(type(p) is not int or not -1 <= p < i for i, p in enumerate(parents))):
            raise ValueError('Invalid skeleton hierarchy')
        labels = [_name(n) if soma else n for n in names]
        if len(set(labels)) != len(labels):
            raise ValueError('Ambiguous joint names')
        if soma and (names[0] != 'Root' or names[1] != 'Hips' or parents[1] != 0 or parents.count(0) != 1):
            raise ValueError('Invalid Body skeleton root')
    except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, OverflowError, zlib.error) as exc:
        raise ValueError(tr('Не удалось прочитать скелет. Откройте полную папку result.')) from exc

    unit = om.MTime.uiUnit()
    rate = om.MTime(1, om.MTime.kSeconds).asUnits(unit)
    end = start + (len(samples)-1)*rate/fps
    times = om.MTimeArray([om.MTime(start+k*rate/fps, unit) for k in range(len(samples))])
    selection = c.ls(sl=True, long=True) or []
    old_ns = c.namespaceInfo(currentNamespace=True, absoluteName=True)
    relative = c.namespace(q=True, relativeNames=True)
    auto = c.autoKeyframe(q=True, state=True)
    now = c.currentTime(q=True)
    try:
        c.autoKeyframe(state=False)
        c.namespace(relativeNames=False)
        c.namespace(set=':')
        i = 1
        while c.namespace(exists='BVM_Take_%03d' % i):
            i += 1
        ns = 'BVM_Take_%03d' % i
        c.namespace(add=ns)
        group = c.createNode('transform', name=ns+':Motion')
        joints = {}
        first = 1 if soma else 0
        for j in range(first, len(names)):
            parent = joints.get(parents[j], group)
            node = c.createNode('joint', name=ns+':'+labels[j], parent=parent)
            joints[j] = node
            c.setAttr(node+'.segmentScaleCompensate', False)
            c.setAttr(node+'.radius', .65)
            if neutral:
                transform = om.MMatrix(neutral[j])
                if parents[j] in joints:
                    transform *= om.MMatrix(neutral[parents[j]]).inverse()
                path = om.MSelectionList().add(node).getDagPath(0)
                om.MFnTransform(path).setTransformation(om.MTransformationMatrix(transform))
                c.setAttr(node+'.scale', 1., 1., 1.)
        if neutral:
            c.dagPose(list(joints.values()), bindPose=True, save=True, name=ns+':BindPose')
        for j, node in joints.items():
            values = []
            previous = None
            for row in samples:
                local = om.MMatrix(row[j])
                if world and parents[j] in joints:
                    local *= om.MMatrix(row[parents[j]]).inverse()
                elif not world and soma and j == first:
                    local *= om.MMatrix(row[0])
                tm = om.MTransformationMatrix(local)
                euler = tm.rotation(asQuaternion=True).asEulerRotation()
                if previous is not None:
                    euler = euler.closestSolution(previous)
                previous = euler
                values.append(list(local)[12:15] + [euler.x, euler.y, euler.z])
            _curves(node, times, values, om, oma, c)
        if set_range:
            c.playbackOptions(minTime=start, maxTime=max(start+1, end),
                              animationStartTime=start, animationEndTime=max(start+1, end))
        return dict(namespace=ns, group=group, skeleton=joints[first], joints=len(joints),
                    start=start, end=end, source_fps=fps, scene_fps=rate)
    finally:
        c.namespace(set=old_ns)
        c.namespace(relativeNames=relative)
        c.currentTime(now, update=True)
        if selection:
            c.select(selection, replace=True)
        else:
            c.select(clear=True)
        c.autoKeyframe(state=auto)
