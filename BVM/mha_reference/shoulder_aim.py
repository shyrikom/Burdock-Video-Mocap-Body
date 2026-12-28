"""Drive Howler's clavicle aim targets from chest-relative collar motion."""
import math


def aim_control(target, side):
    import maya.cmds as c

    arm = target['entries'].get('upperarm.' + side, {})
    if not arm.get('target'):
        return None
    namespace = arm['target'].split('|')[-1].rpartition(':')[0]
    name = (namespace + ':' if namespace else '') + 'clavicle_' + side + '_ctrl'
    matches = [node for node in c.ls(name, long=True) or [] if node.startswith(target['root'] + '|')]
    if len(matches) == 1:
        control = matches[0]
        if c.listConnections(control + '.translate', s=False, d=True, type='aimConstraint') and all(
            c.getAttr(control + '.t' + axis, keyable=True) and not c.getAttr(control + '.t' + axis, lock=True)
            for axis in 'xyz'
        ):
            return control
    return None


def apply(layer, target, neutral, data, mapping, start, end, fps, cancelled=None):
    if target['kind'] != 'howler':
        return {}
    import maya.cmds as c
    import maya.api.OpenMaya as om
    from .support_fk import SupportWriter
    from .rig_bridge import _blend

    entries = target['entries']
    spine = [key for key in entries if key.startswith('spine') and key[5:].isdigit()]
    if not spine:
        return {}
    chest = entries[max(spine,key=lambda key:int(key[5:]))]['source']
    def rotation(matrix):
        return om.MTransformationMatrix(om.MMatrix(matrix)).rotation(asQuaternion=True)
    def point(matrix):
        return om.MPoint(*list(matrix)[12:15])
    def wm(node):
        return c.xform(node, q=True, ws=True, matrix=True)
    def offset(rows, a, b):
        return point(rows[b])-point(rows[a])
    mapped = rotation(mapping)
    rest = data['neutral']
    chest_idx = data['names'].index('Chest')
    rest_chest = rotation(rest[chest_idx])
    target_rest_chest = rotation(neutral[chest]['matrix'])
    changes = {}
    prepared = []
    for side, prefix in [('l','Left'),('r','Right')]:
        if 'clavicle.'+side not in entries:
            continue
        collar = entries['clavicle.'+side]['source']
        arm = entries['upperarm.'+side]
        ctrl = aim_control(target, side)
        if not ctrl:
            continue
        a,b = [data['names'].index(prefix+n) for n in ('Shoulder','Arm')]
        source_neutral = offset(rest,a,b).rotateBy(mapped).normal()
        target_neutral = om.MVector(*neutral[arm['source']]['position'])-om.MVector(*neutral[collar]['position'])
        row = dict(side=side, ctrl=ctrl, arm=arm, collar=collar, a=a, b=b,
                   source_neutral=source_neutral, target_neutral=target_neutral, samples=[])
        prepared.append(row)
    if not prepared:
        return {}
    writer = SupportWriter(layer)
    for frame in range(start,end+1):
        if cancelled and cancelled():raise ValueError('Перенос отменён.')
        c.currentTime(frame,update=True)
        t = min((frame-start)*data['fps']/fps,len(data['world'])-1)
        lo=int(t);hi=min(lo+1,len(data['world'])-1);part=t-lo
        first,last=data['world'][lo],data['world'][hi]
        chest_sample=rotation(_blend(first[chest_idx],last[chest_idx],part))
        chest_world=rotation(wm(chest))
        for row in prepared:
            a,b=row['a'],row['b']
            v=(offset(first,a,b)*(1-part)+offset(last,a,b)*part).rotateBy(chest_sample.inverse()).rotateBy(rest_chest).rotateBy(mapped)
            swing=om.MQuaternion(row['source_neutral'],v.normal())
            aim=row['target_neutral'].rotateBy(swing).rotateBy(target_rest_chest.inverse()).rotateBy(chest_world)
            origin=point(wm(row['collar']))
            arm=row['arm']
            row['samples'].append((origin+aim, rotation(wm(arm['target'])), point(wm(arm['source']))))
    for row in prepared:
        ctrl=row['ctrl'];arm=row['arm']
        plugs=[ctrl+'.translate'+a for a in 'XYZ']
        from .layer_edit import include_channels
        include_channels(layer,plugs)
        errors=[];travel=[];compensation=0.
        parent=c.listRelatives(ctrl,parent=True,fullPath=True)[0]
        for i,(goal,arm_rotation,old_arm) in enumerate(row['samples']):
            if cancelled and cancelled():raise ValueError('Перенос отменён.')
            frame=start+i
            c.currentTime(frame,update=True)
            # Convert the world offset into local channel units. Using an
            # offset preserves the controller's rotate pivot and neutral offset.
            inv=om.MMatrix(wm(parent)).inverse()
            delta=goal*inv-point(wm(ctrl))*inv
            vals=[c.getAttr(p)+d for p,d in zip(plugs,delta)]
            def write(p,v):
                c.setKeyframe(p,animLayer=layer,time=frame,value=v,inTangentType='linear',outTangentType='linear')
            for p,v in zip(plugs,vals):write(p,v)
            c.currentTime(frame,update=True)
            mat=om.MTransformationMatrix(om.MMatrix(wm(arm['target'])))
            diff=mat.rotation(asQuaternion=True)*arm_rotation.inverse()
            degrees=math.degrees(2*math.acos(min(1.,abs(diff.w))))
            compensation=max(compensation,degrees)
            if degrees>.015:
                mat.setRotation(arm_rotation)
                # Apply the world rotation through the actual parent space.
                # A finite-difference solve alone can stall near an Euler
                # singularity during inversion. Verify the same full matrix.
                writer.rotate_joint(frame,arm['target'],arm['target'],list(mat.asMatrix()),.00015)
            now=point(wm(arm['source']))
            errors.append((now-goal).length());travel.append((now-old_arm).length())
        if max(errors)>max(1e-5,.01*row['target_neutral'].length()):
            raise ValueError('Положение плеча Howler расходится с целью после переноса.')
        changes[row['side']]=dict(max_pivot_error=max(errors),max_displacement=max(travel),
                                  max_arm_compensation_deg=compensation,frames=len(errors))
    return changes
