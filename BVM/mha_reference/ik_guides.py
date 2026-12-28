"""Keep dormant limb IK chains in range on a full-body FK layer.

Some rigs evaluate both branches of their IK/FK switch for skinning. Leaving
the inactive goal at the origin locks the solver straight as the actor walks
away. This pass is limited to the known chains with a normalized hinge normal.
It never changes a solver, a switch, a referenced hierarchy or an artist curve.
"""
import json
import math
import zlib


def _base_key(plug):
    """Accept a time-keyed translation, never a driven or constrained input."""
    import maya.cmds as c
    curves=c.listConnections(plug,s=True,d=False) or []
    return len(curves)==1 and c.nodeType(curves[0])=='animCurveTL'


def constant_switches(target):
    """Remember unanimated IK/FK switches before adding the FK override.

    The rig can rest in IK. Only the interval actually evaluated in full FK
    qualifies for a guide, as checked again in _samples at each target frame.
    """
    import maya.cmds as c
    result=set()
    if target.get('kind') not in ('howler','mha'):return result
    for key,chain in target.get('limbs',{}).items():
        if key not in ('leg.l','leg.r','arm.l','arm.r'):continue
        state=chain.get('switch')
        if state and c.objExists(state) and c.getAttr(state) in (0.,1.) and not c.listConnections(state,s=True,d=False):
            result.add(key)
    return result


def _guide_layers(target, node, pose_layer):
    """Index only verified guides for this target, without editing any prior layer."""
    import maya.cmds as c
    from . import layer_edit as edit, rig_bridge
    owners={}
    for layer in c.ls(type='animLayer') or []:
        if not c.objExists(layer+edit.DATA) or c.referenceQuery(layer,isNodeReferenced=True):
            continue
        try:
            record=json.loads(c.getAttr(layer+edit.DATA))
            if (not target.get('uuid') or record.get('target_uuid')!=target['uuid']
                    or rig_bridge.layer_root(layer,record)!=target['root']
                    or node not in record.get('ik_guides',[]) or not c.getAttr(layer+'.override')):
                continue
            if record.get('mode')=='poses':
                if pose_layer and layer!=pose_layer:
                    continue
                times={p['maya_frame'] for p in record['poses']}
                curves=[edit._curve(layer,node+'.translate'+axis) for axis in 'XYZ']
                if not times or any(not curve or set(edit._read(curve)[0])!=times for curve in curves):
                    continue
            else:
                if not c.objExists(layer+edit.ORIGINAL):
                    continue
                original=edit._unpack(c.getAttr(layer+edit.ORIGINAL))
                rows=[row for row in original.get('guides',[]) if edit._control(layer,row)==node]
                if len(rows)!=1:
                    continue
                row=rows[0]
                times=range(record['start'],record['end']+1)
                expected=edit._move(row,record['edit']['settings'],original['unit'])
                if 'exit_value' in row:
                    from . import held_exit
                    expected=held_exit.bake(row,expected,record['edit']['settings'],original['radians'])
                if 'blend_floor' in record['edit']:
                    from . import blend_floor
                    expected=blend_floor.shifted(row,expected,blend_floor.offsets(record['edit']))
                # Reuse exactly the artist-edit guard used by the layer editor:
                # ID, parent space, every key value, timing and tangents.
                curves=edit._resolve(layer,row,times,expected)
            for blend in c.animLayer(layer,q=True,blendNodes=True) or []:
                owners[blend]=curves
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,RuntimeError,zlib.error):
            # Incomplete metadata or an artist edit disqualifies that input.
            continue
    return owners


def _owned_translation(owners, plug, axis):
    """Follow inputA through a stack of Reference overrides to the original input.

    Both the membership and the actual inputB curve must match. An ordinary
    constraint, another rig, or an unrelated animation layer breaks the chain.
    """
    import maya.cmds as c
    seen=set()
    while True:
        inputs=c.listConnections(plug,s=True,d=False) or []
        if not inputs or _base_key(plug):
            return bool(seen)
        if len(inputs)!=1 or inputs[0] not in owners or inputs[0] in seen:
            return False
        blend=inputs[0]
        if c.nodeType(blend)!='animBlendNodeAdditiveDL':
            return False
        curves=owners[blend]
        if c.listConnections(blend+'.inputB',s=True,d=False)!=[curves[axis]]:
            return False
        seen.add(blend)
        plug=blend+'.inputA'


def _candidate(target, key, pose_layer=None, dormant=()):
    import maya.cmds as c
    segment,side=key.split('.')
    arm=segment=='arm'
    if arm and target.get('kind')!='howler':
        return
    limb=target.get('limbs',{}).get(key) or {}
    controls=limb.get('controls',[])
    switch=limb.get('switch')
    if len(controls)!=3 or not switch or not switch.endswith('.ikFk'):
        return
    token='arm_'+side+'_hinge' if arm else 'leg_'+side
    effector=('hand_' if arm else 'foot_')+side+'_ik_ctrl'
    candidates=[p for p in target.get('controls',[]) if p.rsplit(':',1)[-1].rsplit('|',1)[-1]==effector]
    if len(candidates)!=1:
        return
    node=candidates[0]
    prefix=node.rsplit('|',1)[-1][:-len(effector)]
    goal=prefix+token+'_ikTarget'
    normal=prefix+token+'_nLocal'
    goals=c.ls(goal,long=True,type='transform') or []
    if len(goals)!=1 or not goals[0].startswith(node+'|'):
        return
    if not c.objExists(normal) or c.nodeType(normal)!='vectorProduct':
        return
    if c.getAttr(normal+'.operation')!=2 or not c.getAttr(normal+'.normalizeOutput'):
        return
    if arm:
        # Only the known inactive hinge. Never drive an unrelated hand
        # with a matching short name or a custom control space.
        if (goals[0]!=node+'|'+goal or switch.rsplit('|',1)[-1]!=prefix+'arm_'+side+'_settings_ctrl.ikFk'
                or not c.objExists(prefix+token+'_f.outputTranslate')
                or not c.isConnected(prefix+token+'_f.outputTranslate',normal+'.input2')):
            return
    if abs(c.getAttr(switch))>1.e-5 or not c.getAttr(node+'.inheritsTransform'):
        return
    if c.lockNode(node,q=True,lock=True)[0]:
        return
    translations=('translateX','translateY','translateZ')
    owned=[]
    underlying=[]
    owners=None
    for index,attr in enumerate(translations):
        plug=node+'.'+attr
        if not c.getAttr(plug,keyable=True) or c.getAttr(plug,lock=True):
            return
        if c.listConnections(plug,s=True,d=False):
            if owners is None:
                owners=_guide_layers(target,node,pose_layer)
            if _owned_translation(owners,plug,index):
                owned.append(attr)
            elif key in dormant and not pose_layer and _base_key(plug):
                # The animated IK goal is inactive. Its input curve remains
                # below the FK capture and is restored on mute or removal.
                underlying.append(attr)
            else:return
        elif not c.getAttr(plug,settable=True):
            return
    if owned and len(owned)!=3:return
    # A keyed or constrained foot space/roll is animator-owned. Do not add
    # an implicit movement track on top of an authored IK setup.
    # IK/FK is often exposed as a proxy here and is keyed by retargeting.
    # Inspect real motion channels rather than counting that proxy as IK keys.
    proxies=('ikFk','alignForward')
    if arm:
        proxies+=('thumbCurl','indexCurl','middleCurl','ringCurl','pinkyCurl','fist','spread')
    attrs=[attr for attr in c.listAttr(node,keyable=True) or []
           if attr not in proxies and attr not in owned+underlying]
    if any(c.listConnections(node+'.'+attr,s=True,d=False) for attr in attrs):
        return
    return dict(node=node,goal=goals[0],controls=controls,side=side,switch=switch)


def arm_guides(source, target, pairs, source_pose, target_transforms, start, end, scale, dormant):
    """Seed the inactive Howler wrist before the first keyed FK evaluation.

    The hinge normal is evaluated even at IK weight zero. Waiting until the
    ground pass leaves a straight arm for every intermediate FK solve.
    The guide uses the moving shoulder plus a short rest offset. Its initial
    keys share the result layer and realign replaces them with the measured
    FK path. The reference graph and the artist's controls stay intact.
    """
    if target.get('kind')!='howler' or start>=end:
        return [],[]
    import maya.cmds as c
    import maya.api.OpenMaya as om
    guides,extra=[],[]
    for side in ('l','r'):
        key='arm.'+side
        if key not in dormant:continue
        chain=_candidate(target,key)
        if not chain:continue
        switch=chain['switch']
        node=chain['node']
        shoulder=next((p['source'] for p in pairs if p['role']=='upperarm.'+side and p.get('switch')==switch),None)
        if not shoulder or any(p['target']==node for p in pairs):continue
        # Only free, default-space IK translations. Skip keyed hands, active
        # space switches and rigs with custom transform setups.
        if any(c.listConnections(node+'.translate'+a,s=True,d=False) for a in 'XYZ'):continue
        if c.objExists(node+'.space') and c.getAttr(node+'.space')!=0:continue
        if any(abs(v)>1.e-8 for v in c.getAttr(node+'.rotateAxis')[0]):continue
        if any(c.listConnections(node+'.'+a,s=True,d=False) for a in
               ('offsetParentMatrix','rotateAxis','rotateOrder','rotatePivot','rotatePivotTranslate','scale','shear')):continue
        if not all(n in target_transforms for n in list(chain['controls'])+[node]):continue
        origin=om.MVector(*source_pose['transforms'][shoulder]['position'])
        a,b,d=(om.MVector(*target_transforms[n]['position']) for n in chain['controls'])
        length=(b-a).length()+(d-b).length()
        offset=om.MVector(*target_transforms[node]['position'])-a
        if length<1.e-6 or not .5*length<offset.length()<1.1*length:continue
        if not any((offset-(om.MVector(*c.getAttr(shoulder+'.translate',time=t)[0])-origin)*scale).length()>.97*length
                   for t in range(start,end+1)):continue
        driver=c.createNode('transform',name='Source_wrist_guide_'+side,parent=source['root'])
        driver=c.ls(driver,long=True)[0]
        c.connectAttr(shoulder+'.translate',driver+'.translate')
        # The retarget adapter maintains the calibrated position offset.
        rest=origin+offset*(.60/scale)
        source_pose['transforms'][driver]=dict(position=list(rest),rotation=[0.,0.,0.])
        extra.append(dict(source=driver,target=node,role='wrist_guide.'+side,
                          rotation=False,translation=True,switch=None))
        guides.append(chain)
    return guides,extra


def _reserve_ratio(ratio, fitting):
    # A moving hip needs temporary space in the dormant IK solver.
    onset=.786 if fitting else .956
    if ratio<=onset:
        return ratio
    return onset+.024*math.tanh((ratio-onset)/.024)


def _samples(chain,times,cancelled,*,fitting=False,arm_reserve=False):
    import maya.cmds as c
    import maya.api.OpenMaya as om
    node=chain['node']
    units=om.MDistance(1.,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    # On a one-key override, getAttr(time=t) can evaluate a stale alternate
    # context of the layer and return the straight bind leg. Read the normal
    # evaluation context for every channel of this pose, including the switch.
    single=len(times)==1
    if single:
        c.currentTime(times[0],update=True)
    def read(plug,t):
        return c.getAttr(plug) if single else c.getAttr(plug,time=t)
    def point(name,t):
        return om.MPoint(*read(name+'.worldMatrix[0]',t)[12:15])
    rows=[]
    risk=False
    for i,t in enumerate(times):
        if not i%12 and cancelled and cancelled():
            raise ValueError('Перенос отменён.')
        if abs(read(chain['switch'],t))>1.e-5:
            return [],False
        hip,knee,foot=(point(n,t) for n in chain['controls'])
        length=hip.distanceTo(knee)+knee.distanceTo(foot)
        if length<=1.e-6:return [],False
        current=point(chain['goal'],t)
        inverse=om.MMatrix(read(node+'.parentInverseMatrix[0]',t))
        risk=risk or current.distanceTo(hip)>.97*length
        # Keep a small, smooth reserve for IK extension. Guide only, no
        # change to the keyed FK leg, foot height or the contact pivot.
        ray=foot-hip
        ratio=ray.length()/length
        # The support pass may move the hip by 10% of a leg, then adjust it
        # again for a planted hand. During those evaluations a fully extended
        # *inactive* IK branch makes the normalized knee cross product zero.
        # Leave working room here only. realign() always recreates the final
        # guide from the measured, finished FK pose with the normal reserve.
        if ratio>0.:
            reserved = .38*math.tanh(ratio/.38) if arm_reserve else _reserve_ratio(ratio,fitting)
            ray=ray*(reserved/ratio)
        delta=(hip+ray-current)*inverse
        local=read(node+'.translate',t)[0]
        row=[v+a*units for v,a in zip(local,delta)]
        if not all(math.isfinite(v) for v in row):return [],False
        rows.append(row)
    return rows,risk


def follow(layer,target,start,end,cancelled=None,pose_layer=None,dormant=()):
    if target.get('kind') not in ('howler','mha') or end<start:return []
    times=list(range(start,end+1))
    chains=[]
    for key in ('leg.l','leg.r'):
        chain=_candidate(target,key,pose_layer,dormant)
        if not chain:continue
        rows,risk=_samples(chain,times,cancelled,fitting=True)
        # A sparse layer may later get poses on either side of this key.
        # Begin the guide track at its first pose, including a quiet stance.
        if not rows or (not risk and end>start):continue
        from .layer_edit import include_channels
        include_channels(layer,[chain['node']+'.translate'+axis for axis in 'XYZ'])
        _write(layer,chain,times,rows)
        chains.append(chain)
    return chains


def fit_wrists(layer, chains, start, end, cancelled=None):
    """Keep dormant Howler IK inside its reach while fitting hand supports.

    The preliminary shoulder estimate can diverge from the keyed FK shoulder
    during an inversion. Use its measured frame and leave room for the solver
    to move the body. realign() replaces these temporary keys after fitting.
    """
    if not chains:
        return
    times=list(range(start,end+1))
    for chain in chains:
        rows,_=_samples(chain,times,cancelled,fitting=True,arm_reserve=True)
        if rows:
            _write(layer,chain,times,rows)


def _write(layer,chain,times,rows):
    import maya.cmds as c
    for t,row in zip(times,rows):
        for axis,value in zip('XYZ',row):
            plug=chain['node']+'.translate'+axis
            if c.setKeyframe(plug,time=t,value=value,animLayer=layer,noResolve=True,
                             inTangentType='linear',outTangentType='linear')!=1:
                raise ValueError('Не удалось записать вспомогательный контрол IK '+plug)


def realign(layer,chains,start,end,cancelled=None):
    times=list(range(start,end+1))
    for chain in chains:
        rows,_=_samples(chain,times,cancelled)
        if not rows:raise ValueError('Изменился режим IK/FK при уточнении контакта.')
        _write(layer,chain,times,rows)
