"""Non-destructive settings for a Reference override layer.

The raw rotation and root curves live on the layer as a compact, immutable
snapshot. Repeated edits always start there, never from a previous filter.
A changed curve, a moved character or missing keys block the affected edit.
Maya undo owns both the edits and their metadata.
"""
import base64
import json
import math
import zlib
from .evaluation import explicit_keys

DATA='.mhaReferenceData'
ORIGINAL='.mhaReferenceOriginal'
_MAX_SNAPSHOT=32*1024*1024


class EditCancelled(ValueError):
    """An interactive edit was stopped before the transaction committed."""


def include_channels(layer,plugs):
    """Keep the pre-layer value of control channels added after retargeting."""
    import maya.cmds as c
    prop=layer+'.mhaRetargetOriginalStatic'
    saved=json.loads(c.getAttr(prop)) if c.objExists(prop) else {}
    changed=False
    for plug in plugs:
        if plug not in saved and not c.listConnections(plug,s=True,d=False):
            saved[plug]=c.getAttr(plug)
            changed=True
        c.animLayer(layer,edit=True,attribute=plug)
    if changed and c.objExists(prop):
        c.setAttr(prop,json.dumps(saved),type='string')


def remove_override(layer):
    """Also recover channels omitted from old layers, e.g. shoulder aim.

    Maya can leave the value of an override on a formerly static plug after
    removing the layer. Read the underlying pose before deleting its graph.
    Connected channels belong to the scene and must never be written here.
    """
    import maya.cmds as c
    from .adapter import retarget_workflow
    if c.getAttr(layer+'.lock'):
        raise ValueError('Сначала разблокируйте слой захвата.')
    props=c.animLayer(layer,q=True,attribute=True) or []
    plugs=[p for p in props if p.rsplit('.',1)[-1] in
           ('translateX','translateY','translateZ','rotateX','rotateY','rotateZ')]
    if not c.getAttr(layer+'.mute'):
        if not c.getAttr(layer+'.mute',settable=True):
            raise ValueError('Невозможно проверить исходную позу. Проверьте канал отключения слоя.')
        c.setAttr(layer+'.mute',True)
    base={plug:c.getAttr(plug) for plug in plugs if c.objExists(plug)}
    retarget_workflow.remove(layer)
    for plug,value in base.items():
        if (c.objExists(plug) and not c.listConnections(plug,s=True,d=False)
                and c.getAttr(plug,settable=True) and abs(c.getAttr(plug)-value)>1.e-9):
            c.setAttr(plug,value)


def defaults(fade=0):
    return dict(weight=100,smooth=0,x=0.,z=0.,fade_in=fade,fade_out=fade)


def checked_settings(values,span,between=False):
    if set(values)!=set(defaults()) or any(isinstance(x,bool) or not isinstance(x,(float,int))
                                          or not math.isfinite(x) for x in values.values()):
        raise ValueError('Некорректные параметры слоя.')
    for key in ('fade_in','fade_out','smooth','weight'):
        if values[key]!=int(values[key]):raise ValueError('Переходы и проценты задаются целыми числами.')
    if not (0<=values['smooth']<=100 and 0<=values['weight']<=100):
        raise ValueError('Допустимый диапазон от 0 до 100%.')
    if min(values['fade_in'],values['fade_out']) < int(between):
        raise ValueError('Для сохранения поз A и B оставьте хотя бы один кадр на каждый переход.')
    if values['fade_in']+values['fade_out']>span:
        raise ValueError('Переходы перекрываются. Вместе они могут занять до %d кадров.'%span)
    if max(abs(values['x']),abs(values['z']))>100000:
        raise ValueError('Сдвиг слишком велик.')
    return values.copy()


def envelope(start,end,settings,held=False):
    # Two zero guards isolate the clip even when a sample is evaluated at
    # fractional times. A/B themselves have exactly zero layer influence.
    n=int(settings['fade_in'])
    m=int(settings['fade_out'])
    def ramp(t):
        return (3.-2.*t)*t*t
    weight=settings['weight']*.01
    rows={start-1:0.,end+1:0.,start+n:weight,end-m:weight}
    for i in range(n):rows[start+i]=weight*ramp(i/n)
    if held:
        # The captured channels themselves blend to B. The last segment
        # stays fully overridden up to B, where the base takes over.
        for i in range(m):
            rows[end-m+i]=weight+(1.-weight)*ramp(i/m) if weight else 0.
        if 0.<weight<1.:rows[end-.5]=1.
        rows[end]=0.
    else:
        for i in range(m):rows[end-i]=weight*ramp(i/m)
    return sorted(rows.items())


def _curve(layer,plug):
    import maya.cmds as c
    if plug==layer+'.weight':
        curve=c.listConnections(plug,d=False,s=True,type='animCurve')
    else:
        curve=c.animLayer(layer,q=True,findCurveForPlug=plug)
    if isinstance(curve,(list,tuple)):
        return curve[0] if len(curve)==1 else None
    return curve or None


def _read(curve):
    import maya.cmds as c
    return (c.keyframe(curve,q=True,tc=True) or [], c.keyframe(curve,q=True,vc=True) or [])


def _close(rows,other,tolerance=2.e-5):
    return len(rows)==len(other) and all(abs(a-b)<tolerance for a,b in zip(rows,other))


def _unit():
    import maya.api.OpenMaya as om
    return (om.MDistance(1.,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit()),
            om.MAngle(1.,om.MAngle.uiUnit()).asRadians())


def _root_node(pairs):
    return next((p['target'] for p in pairs if p['role'] in ('pelvis.position','pelvis')
                 and p.get('translation')),None)


def anchor(pairs):
    import maya.cmds as c
    node=_root_node(pairs)
    return list(c.xform(node,q=True,ws=True,t=True)) if node else None


def _tangents(curve):
    """Remember user-controllable tangents. Auto slopes follow changed key values."""
    import maya.cmds as c
    def query(flag):
        return c.keyTangent(curve,q=True,**{flag:True}) or []
    result={flag:query(flag) for flag in ('inTangentType','outTangentType','weightedTangents')}
    weighted=any(result['weightedTangents'])
    for side in ('in','out'):
        kinds=result[side+'TangentType']
        if 'fixed' in kinds:
            result[side+'Angle']=[a for a,k in zip(query(side+'Angle'),kinds) if k=='fixed']
        if weighted:
            result[side+'Weight']=query(side+'Weight')
    return result


def _same_tangents(curve,saved):
    if saved is None:
        return True
    current=_tangents(curve)
    if 'linear_count' in saved:
        return saved==_compact(current)
    if saved.keys()!=current.keys():
        return False
    return all((_close(values,current[key]) if key.endswith(('Angle','Weight'))
                else values==current[key]) for key,values in saved.items())


def _compact(tangents):
    # Long clips contain thousands of identical unweighted linear flags.
    n=len(tangents['inTangentType'])
    if (not any(tangents['weightedTangents']) and n and
            tangents['inTangentType']==tangents['outTangentType']==['linear']*n):
        return dict(linear_count=n)
    return tangents


def _capture(layer,node,rotate,times,allow_subframes=False):
    import maya.cmds as c
    prefix='rotate' if rotate else 'translate'
    record=dict(id=c.ls(node,uuid=True)[0],prefix=prefix,keys=[],curves=[],tangents=[])
    if rotate:
        record['order']=int(c.getAttr(node+'.rotateOrder'))
    for axis in 'XYZ':
        curve=_curve(layer,node+'.'+prefix+axis)
        if not curve:return None
        stamps,values=_read(curve)
        if allow_subframes and axis=='X' and not _close(stamps,times):
            # Knee contact may require fractional translations. Every axis
            # must still cover the complete range on the same time grid.
            if not stamps or not _close([stamps[0],stamps[-1]],[times[0],times[-1]]):
                return None
            if not set(times).issubset({round(t,5) for t in stamps}):return None
            times=record['times']=stamps
        if not _close(stamps,times) or not _close(values,values):return None
        record['keys'].append(values)
        record['curves'].append(c.ls(curve,uuid=True)[0])
        record['tangents'].append(_compact(_tangents(curve)))
    return record


def _smooth(row,strength,radians):
    if not strength or len(row['keys'][0])<3:return row['keys']
    import maya.api.OpenMaya as om
    # Quaternion midpoints follow the shortest arc across an Euler wrap.
    # Keep endpoints exactly and avoid suppressing an intentional fast swing.
    eulers=[om.MEulerRotation(x*radians,y*radians,z*radians,row['order']) for x,y,z in zip(*row['keys'])]
    q=[e.asQuaternion() for e in eulers]
    out=[eulers[0]]
    for i in range(1,len(q)-1):
        a,b,d=q[i-1:i+2]
        motion=abs(a.x*d.x+a.y*d.y+a.z*d.z+a.w*d.w)
        gain=.5*(strength*.01)*min(1.,max(.1,(motion-.5)/.43))
        value=om.MQuaternion.slerp(b,om.MQuaternion.slerp(a,d,.5),gain)
        angles=value.asEulerRotation()
        angles.reorderIt(row['order'])
        out.append(angles.closestSolution(eulers[i]))
    out.append(eulers[-1])
    return [[e[j]/radians for e in out] for j in range(3)]


def _move(row,settings,unit):
    delta=[unit*settings['x'],unit*settings['z']]
    if not any(delta):return row['keys']
    return [[v+sum(axis[j]*d for axis,d in zip(matrix,delta)) for v,matrix in zip(key,row['axes'])]
            for j,key in enumerate(row['keys'])]


def _space(node,times):
    import maya.cmds as c
    # The Maya transform of the parent may have animation or a global scale.
    # Only the linear part applies to a translation vector.
    axes=[]
    for time in times:
        matrix=c.getAttr(node+'.parentInverseMatrix[0]',time=time)
        if len(matrix)==1:matrix=matrix[0]
        axes.append([list(matrix[0:3]),list(matrix[8:11])])
    return axes


def _write_keys(curves,values,old,cancelled=None):
    import maya.cmds as c
    for curve,sequence,previous in zip(curves,values,old):
        if _close(sequence,previous,1.e-9):continue
        differences=[v-u for v,u in zip(sequence,previous)]
        if max(differences)-min(differences)<1.e-9:
            c.keyframe(curve,e=True,relative=True,valueChange=differences[0])
        else:
            for i,(a,b) in enumerate(zip(sequence,previous)):
                if not i%24 and cancelled and cancelled():raise EditCancelled('Правка отменена.')
                if abs(a-b)>1.e-10:
                    c.keyframe(curve,e=True,absolute=True,index=(i,i),valueChange=a)
        if not _close(_read(curve)[1],sequence):
            raise ValueError('Maya не подтвердила изменение кривой '+curve+'.')


def _write_envelope(layer,start,end,settings,held=False):
    import maya.cmds as c
    plug=layer+'.weight'
    curve=_curve(layer,plug)
    if not curve:raise ValueError('Не найдены ключи веса слоя.')
    wanted=envelope(start,end,settings,held)
    last=max(t for t,v in wanted if t<end) if held else None
    keep=set(t for t,v in wanted)
    # Do not remove the two guard keys. Maya would destroy the curve.
    for time in _read(curve)[0]:
        if time not in keep:c.cutKey(curve,time=(time,time),clear=True)
    for time,value in wanted:
        step=(time<start or time>=end or time==last)
        c.setKeyframe(plug,time=time,value=value,inTangentType='linear',outTangentType='step' if step else 'linear')
        c.keyTangent(curve,time=(time,time),itt='linear',ott='step' if step else 'linear')
    stamps,values=_read(curve)
    if not (_close(stamps,[t for t,v in wanted]) and _close(values,[v for t,v in wanted])):
        raise ValueError('Maya не подтвердила ключи веса слоя.')


def _pack(data):
    blob=json.dumps(data,separators=(',',':'),allow_nan=False).encode('ascii')
    if len(blob)>_MAX_SNAPSHOT:
        raise ValueError('Слишком много ключей для сохранения настроек. Выберите более короткий диапазон.')
    return base64.b64encode(zlib.compress(blob,3)).decode('ascii')


def _unpack(value):
    stream=zlib.decompressobj()
    raw=stream.decompress(base64.b64decode(value,validate=True),_MAX_SNAPSHOT)
    if not stream.eof:raise ValueError('Повреждён сохранённый захват.')
    return json.loads(raw.decode('ascii'))

def _travel_fraction(points,states):
    """Distribute horizontal correction while moving and changing support.

    A rigid offset preserves all steps. The extra A-to-B displacement belongs
    in the travelling part of the clip, before foot anchors are computed.
    """
    if len(points)<2:return [0.]*len(points)
    dx=points[-1][0]-points[0][0]
    dz=points[-1][2]-points[0][2]
    length=math.hypot(dx,dz)
    velocity=[]
    for a,b in zip(points,points[1:]):
        x,z=b[0]-a[0],b[2]-a[2]
        forward=max(0.,(x*dx+z*dz)/length) if length>1.e-6 else 0.
        velocity.append(.76*forward+.24*math.hypot(x,z))
    floor=sum(velocity)*.055/len(velocity)
    if floor<1.e-8:floor=1.
    raw=[]
    for i,speed in enumerate(velocity):
        planted=0
        if states:
            planted=sum(int(a>0 and b>0) for a,b in zip(states[i],states[i+1]))
        raw.append((speed+floor)*(1.,.65,.12)[min(2,planted)])
    # Taper velocities, without filtering the captured poses themselves.
    for _ in range(3):
        raw=[.25*(raw[max(i-1,0)]+2*x+raw[min(i+1,len(raw)-1)]) for i,x in enumerate(raw)]
    total=sum(raw)
    result=[0.]
    for v in raw:result.append(result[-1]+v/total)
    result[-1]=1.
    return result


def place_path(layer,pairs,start,end,boundary,data,cancelled=None):
    """Match the two planar root positions before solving support."""
    import maya.cmds as c
    node=_root_node(pairs)
    if not node or not all(boundary):return {}
    times=list(range(start,end+1))
    row=_capture(layer,node,False,times)
    if not row:return {}
    path=[]
    for frame in times:
        if cancelled and cancelled():raise ValueError('Перенос отменён.')
        c.currentTime(frame,update=True)
        path.append(anchor(pairs))
    src=data.get('states')
    states=[src[round(i*(len(src)-1)/(end-start))] for i in range(len(path))] if src else []
    u=_travel_fraction(path,states)
    offsets=[[b[j]-p[j] for j in (0,2)] for b,p in zip(boundary,(path[0],path[-1]))]
    basis=_space(node,times)
    new=[]
    for axis,values in enumerate(row['keys']):
        values_new=[]
        for a,x,axes in zip(u,values,basis):
            delta=[(1.-a)*v+a*w for v,w in zip(*offsets)]
            values_new.append(x+sum(m[axis]*shift for m,shift in zip(axes,delta)))
        new.append(values_new)
    _write_keys([c.ls(curve)[0] for curve in row['curves']],new,row['keys'])
    return dict(start_xz=offsets[0],end_xz=offsets[1],method='travel_before_contact')


def initialize(layer,pairs,record,blend_frames=0,initial_position=None,cancelled=None,guides=(),soles=()):
    """Called only inside the transfer's undo/rollback scope."""
    import maya.cmds as c
    start,end=record['start'],record['end']
    if end<=start:return
    # Override rotation is combined as orientations. Per-channel averaging
    # incorrectly unwinds full turns on the way into and out of the clip.
    c.setAttr(layer+'.rotationAccumulationMode',1)
    times=list(range(start,end+1))
    unit,radians=_unit()
    if not _curve(layer,layer+'.weight'):
        raise ValueError('Не удалось найти кривую веса нового слоя.')
    cfg=defaults(blend_frames)
    between=bool(blend_frames)
    snapshot=dict(arms=[],move=None,unit=unit,radians=radians)
    node=_root_node(pairs)
    if node:
        row=_capture(layer,node,False,times,allow_subframes=True)
        if row:
            row['axes']=_space(node,row.get('times',times))
            if between and initial_position is not None:
                c.currentTime(start,update=True)
                head=anchor(pairs)
                change=dict(x=(initial_position[0]-head[0])/unit,z=(initial_position[2]-head[2])/unit)
                values=_move(row,change,unit)
                _write_keys([c.ls(curve)[0] for curve in row['curves']],values,row['keys'])
                row['keys']=values
                record['align_start_cm']=change
            snapshot['move']=row
    if guides:
        from . import ik_guides
        ik_guides.realign(layer,guides,start,end,cancelled)
        snapshot['guides']=[]
        for chain in guides:
            row=_capture(layer,chain['node'],False,times)
            if not row:raise ValueError('Не удалось проверить ключи вспомогательного контрола IK.')
            row['axes']=_space(chain['node'],times)
            snapshot['guides'].append(row)
    if not (record.get('supporting_hands') or record.get('palm_support') or record.get('fingertip_support')):
        for pair in pairs:
            if pair['role'].split('.')[0] not in ('upperarm','lowerarm','hand','clavicle'):continue
            row=_capture(layer,pair['target'],True,times)
            if row:snapshot['arms'].append(row)
    if cancelled and cancelled():raise ValueError('Перенос отменён.')
    ground=bool(between and soles and record.get('ground_y') is not None and snapshot['move']
                and not record.get('supporting_hands'))
    if ground:
        from . import blend_floor
        snapshot['move']=blend_floor.grid(layer,snapshot['move'],times,blend_frames)
    held=False
    if between:
        from . import held_exit
        held=held_exit.prepare(layer,times,snapshot,cancelled)
        if held:
            for curves,values,raw in held_exit.actions(layer,times,snapshot,None,cfg,cancelled):
                if cancelled and cancelled():raise ValueError('Перенос отменён.')
                _write_keys(curves,values,raw)
        _write_envelope(layer,start,end,cfg,held)
    c.addAttr(layer,ln=ORIGINAL[1:],dt='string')
    c.setAttr(layer+ORIGINAL,_pack(snapshot),type='string')
    record['edit']=dict(between=between,move=bool(snapshot['move']),smooth=bool(snapshot['arms']),
                        original=cfg,settings=cfg.copy())
    if held:record['edit']['held_exit']=True
    if ground:
        record['edit']['blend_floor']=blend_floor.fit(layer,record,snapshot,cfg,soles,cancelled)
    weight_curve=_curve(layer,layer+'.weight')
    if weight_curve:
        record['edit']['weight_tangents']=_tangents(weight_curve)
        record['edit']['weight_curve']=c.ls(weight_curve,uuid=True)[0]
    record['schema']=3


def _control(layer,row):
    """Match a duplicated referenced UUID by this layer's three original animation curves."""
    import maya.cmds as c
    nodes=c.ls(row['id'],long=True) or []
    if len(nodes)>1:
        matched=[]
        for node in nodes:
            try:
                curves=[_curve(layer,node+'.'+row['prefix']+axis) for axis in 'XYZ']
                if all(curves) and [c.ls(curve,uuid=True)[0] for curve in curves]==row['curves']:
                    matched.append(node)
            except (RuntimeError,ValueError):
                continue
        nodes=matched
    if len(nodes)!=1:raise ValueError('Не удалось однозначно найти контрол этого слоя. Ключи сохранены.')
    return nodes[0]


def _resolve(layer,row,times,expected):
    import maya.cmds as c
    node=_control(layer,row)
    if row['prefix']=='rotate' and c.getAttr(node+'.rotateOrder')!=row['order']:
        raise ValueError('На контроле изменился порядок вращения. Его ключи сохранены.')
    if row['prefix']=='translate' and 'axes' in row:
        for actual,reference in zip(_space(node,times),row['axes']):
            if not all(_close(a,b) for a,b in zip(actual,reference)):
                raise ValueError('Изменилось пространство контрола перемещения. Повторите перенос на отдельный слой.')
    curves=[]
    for j,axis in enumerate('XYZ'):
        curve=_curve(layer,node+'.'+row['prefix']+axis)
        if not curve or c.ls(curve,uuid=True)!=[row['curves'][j]]:
            raise ValueError('Не найдена исходная кривая на этом слое. Ключи сохранены.')
        stamps,actual=_read(curve)
        if (not _close(stamps,times) or not _close(actual,expected[j]) or
                ('tangents' in row and not _same_tangents(curve,row['tangents'][j]))):
            raise ValueError('Ключи на '+node.rsplit('|',1)[-1]+' изменены вручную. Правка пропущена, чтобы сохранить вашу работу.')
        curves.append(curve)
    return curves


@explicit_keys()
def apply(layer,settings=None,cancelled=None,progress=None):
    """Apply only the changed channel groups. None restores first placement."""
    import maya.cmds as c
    from .adapter import operation_transaction
    def check():
        if cancelled and cancelled():raise EditCancelled('Правка отменена.')
        return False
    if not layer or not c.objExists(layer+ORIGINAL) or not c.objExists(layer+DATA):
        raise ValueError('Выберите слой движения, созданный этой версией Reference.')
    if c.getAttr(layer+'.lock') or c.referenceQuery(layer,isNodeReferenced=True):
        raise ValueError('Слой заблокирован или находится в референсе.')
    record=json.loads(c.getAttr(layer+DATA))
    cfg=record['edit']
    original=_unpack(c.getAttr(layer+ORIGINAL))
    start,end=record['start'],record['end']
    unit,radians=_unit()
    if (abs(unit-original['unit'])>1.e-7 or abs(radians-original['radians'])>1.e-7):
        raise ValueError('Верните единицы длины и угла Maya, в которых был сделан перенос.')
    old=cfg['settings']
    new=checked_settings(cfg['original'] if settings is None else settings,end-start,cfg['between'])
    if old==new:return
    times=list(range(start,end+1))
    actions=[]
    held=cfg.get('held_exit',False)
    move=(new['x'],new['z'])!=(old['x'],old['z'])
    smooth=new['smooth']!=old['smooth']
    weight_change=any(new[k]!=old[k] for k in ('weight','fade_in','fade_out'))
    ground='blend_floor' in cfg
    if smooth and not cfg['smooth']:raise ValueError('На этом захвате руки поддерживают тело. Их ключи защищены.')
    if move and not original['move']:raise ValueError('Для этого слоя не найден контрол перемещения.')
    if held or ground:
        from . import held_exit,blend_floor
        actions=held_exit.actions(layer,times,original,old,new,cancelled=check,offsets=blend_floor.offsets(cfg),
                                  refit=ground and weight_change)
    elif smooth:
        for row in original['arms']:
            check()
            expected=_smooth(row,old['smooth'],radians)
            actions.append((_resolve(layer,row,times,expected),_smooth(row,new['smooth'],radians),expected))
    if not (held or ground) and move:
        row=original['move']
        for item in [row]+original.get('guides',[]):
            check()
            expected=_move(item,old,unit)
            actions.append((_resolve(layer,item,item.get('times',times),expected),_move(item,new,unit),expected))
    if weight_change:
        curve=_curve(layer,layer+'.weight')
        if not curve:raise ValueError('Вес слоя был изменён вручную. Его ключи сохранены.')
        stamps,values=_read(curve)
        expected=envelope(start,end,old,held)
        if not (_close(stamps,[t for t,v in expected]) and _close(values,[v for t,v in expected])
                and ('weight_curve' not in cfg or c.ls(curve,uuid=True)==[cfg['weight_curve']])
                and _same_tangents(curve,cfg.get('weight_tangents'))):
            raise ValueError('Ключи веса слоя изменены вручную. Они сохранены.')
    check()
    if progress:progress('Обновляю ключи слоя')
    with operation_transaction('Edit Reference motion',ensure_undo=True,restore_layers=True,suspend_viewport=True):
        for curves,result,expected in actions:
            check()
            _write_keys(curves,result,expected,check)
        if weight_change:
            _write_envelope(layer,start,end,new,held)
            if ground:
                if progress:progress('Проверяю опору стоп после смешивания')
                check()
                cfg['blend_floor']=blend_floor.fit(layer,record,original,new,cancelled=check)
            curve=_curve(layer,layer+'.weight')
            cfg['weight_tangents']=_tangents(curve)
            cfg['weight_curve']=c.ls(curve,uuid=True)[0]
        check()
        cfg['settings']=new
        c.setAttr(layer+DATA,json.dumps(record),type='string')
    return new
