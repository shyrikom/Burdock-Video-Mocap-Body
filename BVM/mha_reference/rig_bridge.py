"""Reference -> installed MHA control adapters. No modifications to vendor rigs."""
import hashlib,json,math,re
from .motion_data import FILENAME as MOTION_FILE, load_motion
from pathlib import Path
from .paths import ROOT, RETARGET_CACHE
from . import VERSION

KINDS={'mha':'MHA','howler':'Howler','advanced_skeleton':'AdvancedSkeleton','humanoid_skeleton':'Скелет гуманоида','custom_humanoid':'Профиль гуманоида'}
REQUIRED=('pelvis','head','upperarm.l','lowerarm.l','hand.l','upperarm.r','lowerarm.r','hand.r','thigh.l','calf.l','foot.l','thigh.r','calf.r','foot.r')


def reference_id(node):
    """Referenced DAG nodes share UUIDs across instances. Reference nodes identify the copies."""
    import maya.cmds as c
    if not c.referenceQuery(node,isNodeReferenced=True):
        return ''
    ref=c.referenceQuery(node,referenceNode=True)
    top=c.referenceQuery(node,referenceNode=True,topReference=True)
    # Include both levels for nested references (a character inside a set).
    return '/'.join(c.ls(n,uuid=True)[0] for n in dict.fromkeys((top,ref)))


def target_exists(target):
    import maya.cmds as c
    root=target['root']
    return (c.ls(root,uuid=True)==[target['uuid']] and
            ('reference_id' not in target or reference_id(root)==target['reference_id']))


def _member_root(roots,members):
    """A layer driving two copies cannot be attributed to either automatically."""
    found={r for r in roots if any(n==r or n.startswith(r+'|') for n in members)}
    return next(iter(found)) if len(found)==1 else None


def layer_root(layer,data):
    """Resolve the live owner, including legacy scenes containing repeated references."""
    import maya.cmds as c
    candidates=c.ls(data['target_uuid'],long=True) or []
    if not candidates:return None
    saved=data.get('target_root')
    ref=data.get('target_reference')
    if len(candidates)==1 and saved==candidates[0]:
        if ref is not None and reference_id(saved)!=ref:return None
        return saved
    # The namespace can be renamed. A loaded sibling can be the only UUID match
    # while the actual owner is unloaded. Use the physical connections in both cases.
    plugs=c.animLayer(layer,q=True,attribute=True) or []
    nodes=list(dict.fromkeys(p.rsplit('.',1)[0] for p in plugs))
    if not nodes:return None
    root=_member_root(candidates,c.ls(nodes,long=True) or [])
    if root and (ref is None or reference_id(root)==ref):return root
    return None


def inspect_target(selected=None):
    import maya.cmds as c
    try:from .adapter import motion_profiles
    except ImportError:raise ValueError('Не найден MHA Animation Workbench. Нужна установленная версия с Retarget / Reference Pose (alpha76).')
    nodes=c.ls(selected,long=True) if selected else c.ls(selection=True,long=True)
    if len(nodes or [])!=1:raise ValueError('Выберите один главный контрол, root или группу персонажа.')
    from .character_profiles import inspect
    p=inspect(nodes[0])
    if p.get('kind') not in KINDS or p.get('quadruped'):
        raise ValueError('Риг не распознан как гуманоид. Выберите один риг или задайте профиль соответствий.')
    missing=[r for r in REQUIRED if not p['entries'].get(r,{}).get('target')]
    if missing:raise ValueError('Не найдены обязательные контролы: '+', '.join(missing))
    if c.upAxis(q=True,axis=True)!='y':raise ValueError('Перенос Reference пока требует сцену Y up.')
    p['uuid']=c.ls(p['root'],uuid=True)[0]
    p['reference_id']=reference_id(p['root'])
    return p


def cache_path(folder):
    folder=Path(folder)
    companion=folder/MOTION_FILE
    if companion.is_file():
        return companion
    stamp=['support-motion-v3',str(folder.resolve())]+[(folder/n).stat().st_mtime_ns for n in ('result.json','animation.npz')]
    name = hashlib.sha256(json.dumps(stamp).encode()).hexdigest()[:20]+'.json.gz'
    legacy = ROOT/'retarget_cache'/name
    return legacy if legacy.is_file() else RETARGET_CACHE/name


def _source_bindings(target,fingers):
    """Semantic names are explicit: SOMA LeftLeg is the thigh, not the calf."""
    direct={'pelvis':'Hips','head':'Head'}
    for side,prefix in (('l','Left'),('r','Right')):
        for role,name in (('clavicle','Shoulder'),('upperarm','Arm'),('lowerarm','ForeArm'),('hand','Hand'),('thigh','Leg'),('calf','Shin'),('foot','Foot'),('ball','ToeBase')):direct[role+'.'+side]=prefix+name
        if fingers:
            for digit in ('thumb','index','middle','ring','pinky'):
                for i in range(1,4):direct[digit+str(i)+'.'+side]=prefix+'Hand'+digit.title()+str(i if digit=='thumb' else i+1)
                if digit!='thumb':direct[digit+'_metacarpal.'+side]=prefix+'Hand'+digit.title()+'1'
    result={role:(name,name,0.) for role,name in direct.items() if role in target['entries']}
    for prefix,chain in (('spine',['Spine1','Spine2','Chest']),('neck',['Neck1','Neck2'])):
        roles=sorted([r for r in target['entries'] if re.fullmatch(prefix+r'\d*',r)],key=lambda r:int(r[len(prefix):] or 0))
        for i,role in enumerate(roles):
            t=(i+1)/len(roles)*len(chain)-1;t=max(0.,t);a=int(t);b=min(a+1,len(chain)-1)
            result[role]=(chain[a],chain[b],t-a)
    return result


def _specs(target,names,fingers):
    index={name:i for i,name in enumerate(names)}
    return {role:(index[a],index[b],weight) for role,(a,b,weight) in _source_bindings(target,fingers).items()
            if a in index and b in index}


def _pairs(source,target):
    import maya.cmds as c
    from .adapter import propose
    pairs=propose(source,target)['pairs']
    if target['kind']=='howler' and any(re.fullmatch(r'neck\d*', pair['role']) for pair in pairs):
        head=next(pair for pair in pairs if pair['role']=='head')
        follow=head['target']+'.neckFollow'
        # Reference drives the neck and head separately. Automatic neck follow
        # feeds head motion back into its own parent space on this profile.
        if not head.get('switch') and c.objExists(follow):
            head['switch']=follow
    if target.get('motion_control'):
        pelvis=next(pair for pair in pairs if pair['role']=='pelvis')
        pelvis['translation']=False
        pairs=[pair for pair in pairs if pair['role']!='pelvis.position']
        pairs.append(dict(pelvis,role='pelvis.position',target=target['motion_control'],
                          rotation=False,translation=True,switch=None))
    return pairs


def _require_adapter():
    from .adapter import retarget
    if getattr(retarget,'REFERENCE_WORLD_PASSES',0)<32:
        import importlib
        importlib.reload(retarget)
        if getattr(retarget,'REFERENCE_WORLD_PASSES',0)<32:
            raise ValueError('Нужна совместимая сборка MHA Animation Workbench с поддержкой Reference (REFERENCE_WORLD_PASSES ≥ 32).')
    return retarget


def check_channels(target,names=None,fingers=True):
    """Check the selected rig without creating any transfer nodes or keys."""
    import maya.cmds as c
    from .adapter import writable
    retarget=_require_adapter()
    roles=_source_bindings(target,fingers) if names is None else _specs(target,names,fingers)
    missing=[role for role in REQUIRED if role not in roles]
    if missing:
        raise ValueError('В захваченном движении не найдены обязательные кости: '+', '.join(missing))
    missing_joints=[entry['source'] for role,entry in target['entries'].items()
                    if role in roles and not c.objExists(entry['source'])]
    if missing_joints:
        raise ValueError('В персонаже не найдены кости:\n'+'\n'.join(missing_joints))
    # The adapter only needs the source identity and role entries to plan
    # destination channels. Actual source nodes are created during transfer.
    source=dict(root='ReferenceCapture',entries={role:dict(source=role) for role in roles},ambiguous=[])
    pairs=_pairs(source,target)
    blocked=[]
    checked=set()
    seen_targets=set()
    for pair in pairs:
        node=retarget.node_path(pair['target'])
        if node in seen_targets:
            raise ValueError('Один контрол используется в нескольких соответствиях: '+node)
        seen_targets.add(node)
        from .signed_retarget import check as check_space
        check_space(node, pair['role'])
        attrs=()
        if pair['rotation']:
            attrs+=('rotateX','rotateY','rotateZ')
        if pair['translation']:
            attrs+=('translateX','translateY','translateZ')
        plugs=[node+'.'+attr for attr in attrs]
        if pair.get('switch'):
            plugs.append(pair['switch'])
        for plug in plugs:
            if plug in checked:
                continue
            checked.add(plug)
            try:writable([plug],allow_referenced=True,allow_layers=True)
            except RuntimeError:blocked.append(plug)
    if blocked:
        raise ValueError('Для переноса нужны доступные каналы:\n'+'\n'.join(blocked))
    motion=any(pair['translation'] and pair['role'] in ('pelvis','pelvis.position') for pair in pairs)
    return dict(channels=len(checked),motion=motion)


def _blend(a,b,t):
    import maya.api.OpenMaya as om
    if t==0:return om.MMatrix(a)
    ma,mb=(om.MTransformationMatrix(om.MMatrix(x)) for x in (a,b));m=om.MTransformationMatrix()
    m.setRotation(om.MQuaternion.slerp(ma.rotation(asQuaternion=True),mb.rotation(asQuaternion=True),t))
    m.setTranslation(ma.translation(om.MSpace.kTransform)*(1-t)+mb.translation(om.MSpace.kTransform)*t,om.MSpace.kTransform)
    return m.asMatrix()


def _basis(left,right):
    import maya.api.OpenMaya as om
    x=om.MVector(*left)-om.MVector(*right);x.y=0
    if x.length()<1e-5:raise ValueError('Не удалось определить направление таза / плеч в опорной позе.')
    x.normalize();y=om.MVector(0,1,0);z=x^y
    return om.MMatrix([x.x,x.y,x.z,0,y.x,y.y,y.z,0,z.x,z.y,z.z,0,0,0,0,1])


def stride_scale(body_scale,source_pose,source,target_pose,target):
    """Avoid sizing a character's stride by its arms on a stylised rig.

    The Workbench estimate covers small differences of proportion. Once
    both legs disagree by more than the 10% vertical support allowance, use
    their combined neutral length, independent of the animated frame.
    """
    def lengths(profile,pose):
        result=[]
        for side in ('.l','.r'):
            points=[pose['transforms'][profile['entries'][role+side]['source']]['position']
                    for role in ('thigh','calf','foot')]
            result.append(math.dist(points[0],points[1])+math.dist(points[1],points[2]))
        return result
    src=lengths(source,source_pose)
    dst=lengths(target,target_pose)
    if min(src+dst)<=1.e-6:
        return body_scale
    ratio=[body_scale*a/b for a,b in zip(src,dst)]
    if min(ratio)>1.10 or max(ratio)<.90:
        return sum(dst)/sum(src)
    return body_scale


def check_placement(target_uuid,start,target_end,count,source_fps,blend_frames=0,target_root=None):
    import maya.api.OpenMaya as om
    import maya.cmds as c
    fps=om.MTime(1.,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
    start=int(start)
    if count<2 or not math.isfinite(source_fps) or source_fps<=0:
        raise ValueError('Для переноса нужен отрезок движения. Для единичного кадра выберите «Одна поза».')
    if target_end is None:
        end=start+round((count-1)*fps/source_fps)
        if end<=start:raise ValueError('Слишком короткий отрезок для частоты Maya. Добавьте кадры видео.')
    else:
        end=int(target_end)
        if end-start<2:raise ValueError('Между позами должен быть хотя бы один кадр Maya.')
        if int(blend_frames)!=blend_frames or blend_frames<1 or 2*blend_frames>end-start:
            raise ValueError('Два перехода должны помещаться между позами. Измените длину перехода.')
    if end-start>1000:raise ValueError('Для одного переноса выберите до 1001 кадра Maya.')
    for layer in layers(target_uuid,target_root):
        old=json.loads(c.getAttr(layer+'.mhaReferenceData'))
        lo=max(start,int(old['start']))
        hi=min(end,int(old['end']))
        if target_end is not None:
            # A pose layer is a valid source for either endpoint. Touching
            # another clip only at a protected endpoint is also harmless.
            if old.get('mode')=='poses' or hi<=start or lo>=end:continue
        if lo<=hi:
            raise ValueError('Кадры %d–%d уже заняты слоем «%s». Выберите другой отрезок Maya или удалите этот слой во вкладке «Результаты».'%(lo,hi,layer))
    return end


def _pose_limits(target,start,end):
    import maya.cmds as c
    watched=list(dict.fromkeys(target['entries'][role]['source'] for role in REQUIRED))
    values=[]
    for frame in (end,start):
        c.currentTime(frame,update=True)
        for node in watched:
            values.extend(c.xform(node,q=True,ws=True,matrix=True))
    return values


from .evaluation import synchronous

@synchronous
def transfer(folder,target_root,start=1,contacts=True,fingers=True,set_range=True,cancelled=None,progress=None,source_frame=None,target_end=None,blend_frames=5,pose_layer=None,free_hands=True,grips=('auto','auto')):
    import maya.cmds as c
    import maya.api.OpenMaya as om
    from .adapter import motion_profiles,retarget_pose,retarget_workflow
    retarget=_require_adapter()
    from .adapter import operation_transaction
    target=inspect_target(target_root);folder=Path(folder);cache=cache_path(folder)
    if not cache.exists():raise ValueError('Сначала подготовьте калибровку результата.')
    meta=json.loads((folder/'result.json').read_text(encoding='utf8'))
    data=load_motion(folder,cache,meta)
    check_channels(target,data['names'],fingers)
    from .pose_consistency import prepare
    consistency=prepare(data,meta,contacts and target_end is None and not any(
        meta.get(k) for k in ('palm_contacts','fingertip_contacts','knee_contacts')))
    if meta.get('mode')=='body':
        if contacts and source_frame is None and target_end is None:
            from .support_balance import stabilize
            balance=stabilize(data,meta)
            if balance:consistency['balance']=balance
        from .observed_pose import observations,recover_grip
        data['pose_observations']=observations(folder,data,meta)
        weighted=any(meta.get(k) for k in ('palm_contacts','fingertip_contacts','knee_contacts'))
        arm=None
        if not weighted:
            arm=recover_grip(data,data['pose_observations'])
            if arm:
                data['recovered_hold']=True
                consistency['occluded_grip']=arm
            if not arm and source_frame is None and target_end is None:
                from . import body_consistency
                upper=observations(folder,data,meta,True)
                consistency['upper']=body_consistency.upper(data,upper,(meta.get('camera') or {}).get('rotation'))
                consistency['occlusion']=body_consistency.limbs(data,data['pose_observations'])
                if fingers and any(g not in ('auto','source') for g in grips):
                    from .grip_projection import guide
                    guided=guide(data,meta,upper,grips)
                    if guided:consistency['grip_projection']=guided
        if source_frame is None and target_end is None:
            if contacts:
                from .weight_transfer import analyse
                from .support_stance import phases
                camera = meta.get('camera') or {}
                field = analyse(data,meta)
                if field:
                    data['weight_transfer'] = field
                    data['support_camera'] = camera
                    spans = phases(data,camera,field)
                    data['support_phases'] = spans
                    if spans and spans[0]['start']==0 and spans[0]['end']==len(data['world']):
                        data['stationary_support'] = spans[0]
            from .upper_posture import refine
            posture=refine(data,bool(arm),weighted)
            if posture:consistency['posture']=posture
    if fingers and meta.get('mode')=='body':
        from . import body_hands
        consistency['fingers']=body_hands.apply(data,meta,folder,grips,target)
    if source_frame is not None:
        try:index=meta['source_frames'].index(int(source_frame))
        except ValueError:raise ValueError('Выбранный кадр отсутствует в результате. Обработайте его окружение.')
        for key in ('world','states','sole_clearance','knee_bend'):
            if data.get(key):data[key]=[data[key][index]]
    start=int(start)
    scene_fps=om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
    if source_frame is not None:
        if target_end is not None:raise ValueError('У одной позы нет второго кадра.')
        end=start
    else:
        end=check_placement(target['uuid'],start,target_end,len(data['world']),data['fps'],blend_frames,target['root'])
    between=target_end is not None
    # Only the source-to-timeline mapping changes. Contacts and all limb
    # solvers sample the same source instant as the animated skeleton.
    fps=((end-start)*data['fps']/(len(data['world'])-1)) if between else scene_fps
    specs=_specs(target,data['names'],fingers);original_selection=c.ls(sl=True,long=True) or []
    def check():
        return bool(cancelled and cancelled())
    from . import layer_edit
    with operation_transaction('BVM Transfer to Character',ensure_undo=True,restore_layers=True,suspend_viewport=True):
        limits=_pose_limits(target,start,end) if between else None
        c.currentTime(start,update=True)
        if progress:progress('Калибровка персонажа')
        from .neutral_pose import snapshot
        # Preserve the rig's rest-pose roll. A position-only straight-arm IK
        # calibration has an axial nullspace and may introduce >100 degrees of
        # humeral twist. Anatomical frame alignment below handles A/T poses.
        from .sole_surface import discover
        soles=discover(target) if contacts and data.get('states') else []
        target_pose=snapshot(target,canonical=False,sole_shapes=soles)
        floor=target_pose.pop('floor',None)
        group=c.createNode('transform',name='MHA_Reference_Source#');group=c.ls(group,long=True)[0];c.setAttr(group+'.visibility',False)
        cm=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
        rest=data['neutral'];names=data['names']
        source_basis=_basis(rest[names.index('LeftLeg')][12:15],rest[names.index('RightLeg')][12:15])
        tp=target_pose['transforms'];left=tp[target['entries']['upperarm.l']['source']]['position'];right=tp[target['entries']['upperarm.r']['source']]['position']
        align=source_basis.inverse()*_basis(left,right)
        def converted(matrix):
            # Maya world matrices stay in centimetres. Convert to the UI unit
            # only at the channel boundary when keying a translation.
            return om.MMatrix(matrix)*align
        source=dict(root=group,kind='reference',entries={},ambiguous=[],limbs={},controls=[],placements=[])
        for role,(a,b,t) in specs.items():
            if not target['entries'][role].get('target'):continue
            node=c.createNode('transform',name='Source_'+role.replace('.','_'),parent=group);node=c.ls(node,long=True)[0]
            c.xform(node,ws=True,matrix=list(converted(_blend(rest[a],rest[b],t))))
            source['entries'][role]=dict(role=role,source=node,target=node,part=target['entries'][role]['part'],switch=None)
        source_pose=dict(root=group,uuid=c.ls(group,uuid=True)[0],kind='reference',transforms=retarget_pose.read([e['source'] for e in source['entries'].values()]))
        from .anatomical_calibration import correct as calibrate_anatomy
        anatomy=calibrate_anatomy(source_pose,target_pose,source,target,rest,names,converted)
        pairs=_pairs(source,target);scale=motion_profiles.motion_scale(source,target)
        body_scale=scale
        if soles and floor is not None and data.get('states'):
            scale=stride_scale(scale,source_pose,source,target_pose,target)
        initial_position=layer_edit.anchor(pairs) if between else None
        if between:
            c.currentTime(end,update=True)
            final_position=layer_edit.anchor(pairs)
            c.currentTime(start,update=True)
        if soles and floor is not None and data.get('states') and not any(
                p.get('translation') and p['role'] in ('pelvis','pelvis.position') for p in pairs):
            raise ValueError('Для опоры стоп нужен контрол перемещения. Укажите его в профиле гуманоида.')
        retarget.validate(pairs,start,end,start,motion_scale=scale,layered=True)
        pose=c.createNode('network',name='MHA_Reference_Calibration#');c.addAttr(pose,ln='mhaCalibrationData',dt='string');c.setAttr(pose+'.mhaCalibrationData',json.dumps(dict(source=source_pose,target=target_pose)),type='string')
        for index,(role,e) in enumerate(source['entries'].items()):
            if check():raise ValueError('Перенос отменён. Изменения персонажа отменены.')
            if progress:progress('Подготовка движения · '+role)
            a,b,t=specs[role];previous=None;node=e['source']
            for i,frame in enumerate(range(start,end+1)):
                sample=min(len(data['world'])-1,i*data['fps']/fps);lo=int(sample);hi=min(lo+1,len(data['world'])-1)
                matrix=converted(_blend(_blend(data['world'][lo][a],data['world'][lo][b],t),_blend(data['world'][hi][a],data['world'][hi][b],t),sample-lo))
                tm=om.MTransformationMatrix(matrix);angles=tm.rotation(asQuaternion=True).asEulerRotation()
                if previous is not None:angles=angles.closestSolution(previous)
                previous=angles;position=tm.translation(om.MSpace.kTransform);factor=180/math.pi if c.currentUnit(q=True,angle=True)=='deg' else 1.;values=[position.x*cm,position.y*cm,position.z*cm]+[v*factor for v in (angles.x,angles.y,angles.z)]
                for attr,value in zip(('tx','ty','tz','rx','ry','rz'),values):c.setKeyframe(node,at=attr,time=frame,value=value,inTangentType='linear',outTangentType='linear')
        if progress:progress('Перенос на контролы · проверка опоры')
        from . import ik_guides
        dormant=ik_guides.constant_switches(target)
        arms,extra=([],[]) if between or source_frame is not None else ik_guides.arm_guides(
            source,target,pairs,source_pose,tp,start,end,scale,dormant)
        if extra:
            c.setAttr(pose+'.mhaCalibrationData',json.dumps(dict(source=source_pose,target=target_pose)),type='string')
        from . import signed_retarget
        mapped = pairs + extra
        special = any(signed_retarget.check(p['target'], p['role'], tp[p['target']]['matrix'])
                      for p in mapped)
        if special:
            result = signed_retarget.transfer(source, target, mapped, start, end, scale, pose, check)
        else:
            result = retarget_workflow.transfer(source, target, mapped, start, end, start,
                                                motion_scale=scale, pose_node=pose, contacts=[], cancelled=check)
        if progress:progress('Согласование движения корпуса и опоры стоп')
        source_hip=source_pose['transforms'][source['entries']['pelvis']['source']]['position'];target_hip=tp[target['entries']['pelvis']['source']]['position']
        preview=list(align)
        for i in (0,1,2,4,5,6,8,9,10):preview[i]*=cm*scale
        preview[12:15]=[b-a*scale for a,b in zip(source_hip,target_hip)]
        if between:
            result['placement']=layer_edit.place_path(result['layer'],pairs,start,end,
                (initial_position,final_position),data,check)
        guides=arms+ik_guides.follow(result['layer'],target,start,end,check,pose_layer if source_frame is not None else None,dormant)
        from .support_motion import correct as correct_support
        # A knee rest at the end of the range must not disable the fit for
        # earlier jumps. Never vary the clearance in a hand-bearing shot.
        body_support=any(meta.get(k) for k in ('palm_contacts','fingertip_contacts'))
        if contacts and body_support and arms:
            ik_guides.fit_wrists(result['layer'],arms,start,end,check)
        knee_intervals=[(i['start']-meta['source_frames'][0],i['end']-meta['source_frames'][0])
                        for i in meta.get('knee_contacts') or ()]
        support=correct_support(result['layer'],target,pairs,data,start,end,fps,scale,soles,floor,check,
                                mapping=preview,different_proportions=(body_scale!=scale),rest_pose=tp,
                                allow_flight=not body_support,knee_intervals=knee_intervals,
                                camera_rotation=(meta.get('camera') or {}).get('rotation')
                                if source_frame is None and not between and meta.get('mode')=='body' else None) if contacts else {}
        if progress:progress('Плечи и руки')
        from .shoulder_aim import apply as apply_shoulder_aim
        shoulder_aim=apply_shoulder_aim(result['layer'],target,tp,data,preview,start,end,fps,check)
        palm_support={}
        if contacts and source_frame is None and meta.get('palm_contacts'):
            if progress:progress('Уточнение опоры ладоней')
            from .palm_transfer import apply as apply_palm_support
            palm_support=apply_palm_support(result['layer'],target,pairs,data,meta,start,end,fps,soles,floor,check)
        fingertip_support={}
        if contacts and fingers and source_frame is None and meta.get('fingertip_contacts'):
            if progress:progress('Уточнение отрыва пальцев')
            from .fingertip_transfer import apply as apply_fingertip_support
            fingertip_support=apply_fingertip_support(result['layer'],target,meta,start,end,fps,data['fps'],soles,floor,check)
        knee_support={}
        if contacts and source_frame is None and meta.get('knee_contacts'):
            if progress:progress('Уточнение опоры коленей')
            from .knee_transfer import apply as apply_knee_support
            pelvis=next((p['target'] for p in pairs if p.get('translation') and p['role'] in ('pelvis','pelvis.position')),None)
            knee_support=apply_knee_support(result['layer'],target,meta,start,end,fps,data['fps'],soles,floor,check,
                                            pelvis=pelvis,data=data,mapping=preview)
        arm_clearance={}
        if contacts and free_hands and soles and floor is not None:
            if progress:progress('Уточнение положения свободных кистей')
            from .arm_skin import apply as clear_free_hands
            capture=meta if source_frame is None else dict(meta,source_frames=[int(source_frame)])
            held={side for side,mode in zip('lr',grips) if fingers and mode not in ('auto','source')}
            arm_clearance=clear_free_hands(result['layer'],target,capture,start,end,fps,floor,check,held)
        palm_hold={}
        if contacts and source_frame is None and meta.get('palm_contacts'):
            from .palm_settle import fit as fit_palm, windows as palm_windows
            if next(palm_windows(meta,start,end,fps),None) is not None:
                if progress:progress('Проверка опоры кистей между ключами')
                palm_hold=fit_palm(result['layer'],target,meta,start,end,fps,soles,floor,check,data,preview)
        height=support.get('posture',{})
        result['contacts']=support.get('contacts',dict(holds=0,before=0.,after=0.))
        result['soles']=support.get('soles',dict(status='unavailable'))
        result['transitions']=dict(method='Source flight and toe/heel support trajectories; no post-contact rotation smoothing')
        result['anatomical_calibration']=anatomy;result['contact_trajectory']=height
        title=re.sub(r'[^a-zA-Z0-9]+','_',str(meta.get('label',''))).strip('_')[:30] or 'Capture'
        layer=c.rename(result['layer'],'BVM_'+title+'_'+str(start).replace('-','m')+'_#');result['layer']=layer
        source_hip=source_pose['transforms'][source['entries']['pelvis']['source']]['position'];target_hip=tp[target['entries']['pelvis']['source']]['position']
        preview=list(align)
        for i in (0,1,2,4,5,6,8,9,10):preview[i]*=cm*scale
        preview[12:15]=[b-a*scale for a,b in zip(source_hip,target_hip)]
        record=dict(schema=2,version=VERSION,anatomy=anatomy,posture=dict(max_shift=height.get('max_shift',0.),max_height=height.get('max_height',0.)),folder=str(folder),target_root=target['root'],target_uuid=target['uuid'],start=start,end=end,source_fps=data['fps'],scene_fps=scene_fps,scale=scale,preview_matrix=preview,roles=[p['role'] for p in pairs],unmapped=[r for r in target['entries'] if r not in source['entries']],source_uuid=c.ls(group,uuid=True)[0],pose_uuid=c.ls(pose,uuid=True)[0],contacts=result['contacts'])
        record['target_reference']=target['reference_id']
        if consistency:record['pose_consistency']=consistency
        for field in ('rest_shift_cm','leg_scale','max_flight_adjustment_cm'):
            if field in height:
                record['posture'][field]=height[field]
        record['soles']=result['soles'];record['ground_y']=floor
        if palm_support:record['palm_support']=palm_support
        if palm_hold:record['palm_hold']=palm_hold
        if fingertip_support:record['fingertip_support']=fingertip_support
        if knee_support:record['knee_support']=knee_support
        if arm_clearance:record['arm_clearance']=arm_clearance
        if shoulder_aim:
            record['shoulder_aim']=shoulder_aim
            record['unmapped']=[role for role in record['unmapped'] if not (role.startswith('clavicle.') and role[-1] in shoulder_aim)]
        if guides:
            record['ik_guides']=[chain['node'] for chain in guides]
            if source_frame is not None:
                # A selected pose bypasses the motion-layer initializer. Floor
                # fitting may have moved the pelvis since the first FK solve.
                ik_guides.realign(layer,guides,start,end,check)
        if source_frame is None:
            if progress:progress('Настройка слоя')
            record['supporting_hands']=bool(meta.get('palm_contacts') or meta.get('fingertip_contacts'))
            record['sample_fps']=fps
            if between:record['placement']=result['placement']
            layer_edit.initialize(layer,pairs,record,blend_frames if between else 0,initial_position,check,
                                  guides=guides,soles=soles)
            if between:
                after=_pose_limits(target,start,end)
                error=max(abs(a-b) for a,b in zip(limits,after))
                if not math.isfinite(error) or error>1.e-3:
                    raise ValueError('Позы A и B не сохранились. Изменения отменены.')
                record['endpoint_max_error']=error
        if check():raise ValueError('Перенос отменён.')
        # Bind disposable helpers to this exact layer. A duplicated layer
        # must never be able to delete the original one's hidden source.
        owner=c.ls(layer,uuid=True)[0]
        for node in (group,pose):
            c.addAttr(node,ln='mhaReferenceOwner',dt='string')
            c.setAttr(node+'.mhaReferenceOwner',owner,type='string')
        record['helper_ids']=sorted(c.ls(c.listRelatives(group,ad=True,f=True) or [],uuid=True) or [])
        c.addAttr(layer,ln='mhaReferenceData',dt='string');c.setAttr(layer+'.mhaReferenceData',json.dumps(record),type='string')
        if set_range and not between:c.playbackOptions(minTime=start,maxTime=end,animationStartTime=start,animationEndTime=end)
        result.update(record)
        if original_selection:c.select(original_selection,r=True)
        else:c.select(clear=True)
    return result


def removable_helpers(layer,record):
    """Never follow a stale UUID into a rig, a reference or another capture."""
    import maya.cmds as c
    owner=c.ls(layer,uuid=True)[0]
    helpers=[]
    for key,kind in (('source_uuid','transform'),('pose_uuid','network')):
        uid=record.get(key)
        if not isinstance(uid,str) or not re.fullmatch(r'[0-9a-fA-F-]{36}',uid):
            continue
        matches=c.ls(uid,long=True) or []
        if len(matches)!=1:
            continue
        node=matches[0]
        if (c.nodeType(node)!=kind or c.referenceQuery(node,isNodeReferenced=True)
                or c.ls(node,uuid=True)!=[uid]):
            continue
        name=node.rsplit('|',1)[-1].rsplit(':',1)[-1]
        if 'helper_ids' in record:
            if not c.objExists(node+'.mhaReferenceOwner') or c.getAttr(node+'.mhaReferenceOwner')!=owner:
                continue
        if kind=='transform':
            if not re.fullmatch('MHA_Reference_Source[0-9]+',name):
                continue
            children=c.listRelatives(node,ad=True,f=True) or []
            if 'helper_ids' in record:
                if children and not set(c.ls(children,uuid=True)).issubset(record['helper_ids']):
                    raise ValueError('В служебную группу добавлены объекты. Вынесите их из группы перед удалением слоя.')
            elif any(not child.rsplit('|',1)[-1].rsplit(':',1)[-1].startswith('Source_')
                     or c.nodeType(child)!='transform' for child in children):
                continue
        elif not re.fullmatch('MHA_Reference_Calibration[0-9]+',name) or not c.objExists(node+'.mhaCalibrationData'):
            continue
        helpers.append(node)
    return helpers


def remove(layer):
    import maya.cmds as c
    from .layer_edit import remove_override
    from .adapter import operation_transaction
    if not c.objExists(layer+'.mhaReferenceData') or c.nodeType(layer)!='animLayer':
        raise ValueError('Выберите слой, созданный Reference.')
    if c.referenceQuery(layer,isNodeReferenced=True) or c.animLayer(layer,q=True,children=True):
        raise ValueError('Нельзя удалить слой из референса или слой с дочерними слоями.')
    record=json.loads(c.getAttr(layer+'.mhaReferenceData'))
    helpers=removable_helpers(layer,record)
    with operation_transaction('BVM Remove Result',ensure_undo=True,restore_layers=True):
        remove_override(layer)
        if helpers:c.delete(helpers)


def layers(target_uuid=None,target_root=None):
    import maya.cmds as c
    result=[]
    for n in c.ls(type='animLayer') or []:
        if c.objExists(n+'.mhaReferenceData'):
            try:
                data=json.loads(c.getAttr(n+'.mhaReferenceData'))
                if (data.get('target_uuid') and (not target_uuid or data['target_uuid']==target_uuid)
                        and (not target_root or layer_root(n,data)==target_root)):
                    result.append(n)
            except (AttributeError,RuntimeError,TypeError,ValueError):
                continue
    return result
