"""Blend into an existing hard cut at B, preserving both lower keys.

A normal fade exposes the held A values right up to B. Instead, aim the
override curves at the actual B values and relinquish the override exactly
at B. This also works when the held lower keys were authored outside MHA.
"""
import math


def progress(x):
    return x*x*(3.-2.*x)


def _cut(start,near,end,scale,angular):
    def delta(a,b):
        x=(a-b)*scale
        return abs(math.remainder(x,math.tau) if angular else x)
    jump=delta(end,near)
    return jump>(math.radians(.05) if angular else .01) and delta(start,near)<.25*jump


def _target(layer,end,unit,radians):
    import maya.cmds as c
    plugs=c.animLayer(layer,q=True,attribute=True) or []
    previous=c.currentTime(q=True)
    muted=c.getAttr(layer+'.mute')
    def values(frame):
        c.currentTime(frame,update=True)
        return {p:c.getAttr(p) for p in plugs}
    try:
        c.setAttr(layer+'.mute',True)
        final=values(end)
        near=values(end-.04)
        before=values(end-.25)
    finally:
        c.setAttr(layer+'.mute',muted)
        c.currentTime(previous,update=True)
    for plug in plugs:
        kind=plug.rsplit('.',1)[-1][:-1]
        if kind not in ('rotate','translate'):continue
        angular=kind=='rotate'
        if _cut(before[plug],near[plug],final[plug],radians if angular else 1./unit,angular):
            return final
    return None


def prepare(layer,times,snapshot,cancelled=None):
    from . import layer_edit as edit
    import maya.cmds as c
    final=_target(layer,times[-1],snapshot['unit'],snapshot['radians'])
    if not final:return False
    previous=snapshot['arms']+snapshot.get('guides',[])
    if snapshot.get('move'):previous.append(snapshot['move'])
    captured={r['curves'][0]:r for r in previous}
    more=snapshot['exit_rows']=[]
    groups={}
    for plug,value in final.items():
        node,attr=plug.rsplit('.',1)
        if attr[:-1] in ('rotate','translate') and attr[-1] in 'XYZ':
            groups.setdefault((node,attr[:-1]),{})[attr[-1]]=value
        else:
            curve=edit._curve(layer,plug)
            if curve and not edit._close(edit._read(curve)[1][-1:],[value]):
                raise ValueError('В позе B другой режим '+attr+'. Согласуйте переключатели рига с захватом перед переходом.')
    for (node,kind),dest in groups.items():
        if cancelled and cancelled():raise ValueError('Перенос отменён.')
        first=edit._curve(layer,node+'.'+kind+'X') if 'X' in dest else None
        row=captured.pop(c.ls(first,uuid=True)[0],None) if first else None
        if not row or len(dest)!=3:
            row=edit._capture(layer,node,kind=='rotate',times,allow_subframes=True) if len(dest)==3 else None
            if not row:
                raise ValueError('Не хватает ключей для перехода в B на '+node.rsplit('|',1)[-1]+'. Проверьте три оси '+kind+'.')
            more.append(row)
        row['exit_value']=[dest[k] for k in 'XYZ']
    if captured:
        raise ValueError('Не удалось проверить все контролы перед позой B. Проверьте привязку.')
    return True


def _portion(t,weight):
    p=progress(t)
    # Composite influence of the capture is w*(1-p), of B is p and
    # of the lower layer is (1-w)*(1-p). Keep zero as a true bypass.
    return p/(weight+(1.-weight)*p) if weight else p


def bake(row,raw,settings,radians):
    if 'exit_value' not in row:return raw
    times=row.get('times') or range(len(raw[0]))
    length=settings['fade_out']
    first=times[-1]-length
    weight=settings['weight']*.01
    dest=row['exit_value']
    out=[axis[:] for axis in raw]
    if row['prefix']=='rotate':
        import maya.api.OpenMaya as om
        def euler(xyz):
            return om.MEulerRotation(xyz[0]*radians,xyz[1]*radians,xyz[2]*radians,row['order'])
        target=euler(dest).asQuaternion()
    for i,t in enumerate(times):
        if t<=first:continue
        portion=_portion((t-first)/length,weight)
        if row['prefix']=='rotate':
            src=euler([axis[i] for axis in raw])
            prior=euler([axis[i-1] for axis in out])
            angles=om.MQuaternion.slerp(src.asQuaternion(),target,portion).asEulerRotation()
            angles.reorderIt(row['order'])
            closest=angles.closestSolution(prior)
            for axis in range(3):out[axis][i]=closest[axis]/radians
        else:
            for axis,x in zip(out,dest):axis[i]+=portion*(x-axis[i])
    return out


def actions(layer,times,snapshot,old,new,cancelled=None,offsets=None,refit=False):
    """Resolve all affected curves before the first write, including hand edits."""
    from . import layer_edit as edit
    unit,radians=snapshot['unit'],snapshot['radians']
    groups=[(r,'rotate') for r in snapshot['arms']]
    if snapshot['move']:groups.append((snapshot['move'],'move'))
    groups.extend((r,'move') for r in snapshot.get('guides',[]))
    groups.extend((r,'unchanged') for r in snapshot.get('exit_rows',[]))
    result=[]
    for row,kind in groups:
        if cancelled and cancelled():raise ValueError('Перенос отменён.')
        def adjusted(settings):
            if settings is None:return row['keys']
            if kind=='rotate':
                raw=edit._smooth(row,settings['smooth'],radians)
            elif kind=='move':
                raw=edit._move(row,settings,unit)
            else:raw=row['keys']
            return bake(row,raw,settings,radians)
        expected=adjusted(old)
        values=adjusted(new)
        if kind=='move' and offsets:
            from . import blend_floor
            expected=blend_floor.shifted(row,expected,offsets)
            if not refit:values=blend_floor.shifted(row,values,offsets)
        if not (refit and kind=='move') and all(edit._close(a,b,1.e-9) for a,b in zip(values,expected)):
            continue
        curves=edit._resolve(layer,row,row.get('times',times),expected)
        result.append((curves,values,expected))
    return result
