"""Measure the skinned soles after a pose blend, on the new override only.

A valid foot plant in each input does not imply a valid plant in a blend of
FK rotations. Sample the visible result. A small upward correction in world
space is shared by the pelvis and dormant IK guides. Never pull a jump down.
"""
import bisect
import math
from . import layer_edit as edit
from .evaluation import synchronous


def _sample(values,times,t):
    i=bisect.bisect_left(times,t)
    if i==len(times):return values[-1]
    if not i or times[i]==t:return values[i]
    return values[i-1]+(t-times[i-1])/(times[i]-times[i-1])*(values[i]-values[i-1])


def grid(layer,row,times,fade):
    """Keep a sparse middle. Resolve the fast parts of the crossfade at 1/4 frame."""
    import maya.cmds as c
    if not all('linear_count' in t or 'linear_count' in edit._compact(t)
               for t in row['tangents']):return row
    original=row.get('times',times)
    length=min(max(12,fade),times[-1]-times[0])
    extra=sorted({t+s*i/4. for i in range(1,4*length) for t,s in ((times[0],1),(times[-1],-1))}
                 -{round(t,5) for t in original})
    if not extra:return row
    node=edit._control(layer,row)
    for axis,values in zip('XYZ',row['keys']):
        curve=edit._curve(layer,node+'.translate'+axis)
        for stamp in extra:
            c.setKeyframe(curve,time=stamp,value=_sample(values,original,stamp),
                          inTangentType='linear',outTangentType='linear')
    result=edit._capture(layer,node,False,times,allow_subframes=True)
    if not result or len(result.get('times',times))!=len(original)+len(extra):
        raise ValueError('Maya не подтвердила промежуточные ключи перехода.')
    result['axes']=edit._space(node,result['times'])
    return result


def shifted(row,raw,offsets):
    changes=offsets.get(row['curves'][0],[])
    if not changes:return raw
    result=[axis[:] for axis in raw]
    for index,delta in changes:
        for axis,amount in zip(result,delta):
            axis[index]+=amount
    return result


def offsets(cfg):
    data=cfg.get('blend_floor',{}).get('shifts')
    return edit._unpack(data) if data else {}


def _lift(height,weight,unit,limit):
    if weight<1.e-5 or height>=.04*unit:return 0.
    return min(limit,(.065*unit-height)/weight)


def _get_shapes(layer,record):
    from . import rig_bridge,sole_surface
    root=rig_bridge.layer_root(layer,record)
    if root:
        shapes=sole_surface.discover(rig_bridge.inspect_target(root))
        if shapes:return shapes
    raise ValueError('Не удалось проверить опору при смешивании. Проверьте, что персонаж загружен и привязан.')


@synchronous
def fit(layer,record,snapshot,settings,shapes=None,cancelled=None):
    import maya.cmds as c
    from .sole_surface import heights
    unit=snapshot['unit']
    start,end=record['start'],record['end']
    times=list(range(start,end+1))
    if not settings['weight']:return {}
    floor=record['ground_y']
    shapes=shapes or _get_shapes(layer,record)
    info={}
    rows=[snapshot['move']]+snapshot.get('guides',[])
    primary=rows[0].get('times',times)
    previous=c.currentTime(q=True)
    muted=c.getAttr(layer+'.mute')
    if muted:c.setAttr(layer+'.mute',False)
    # Unscaled offsets become badly conditioned at very low layer weights.
    # Do not try to repair a buried lower pose by extrapolating metres.
    limit=24.*unit
    try:
        before=[]
        corrections=[]
        for t in primary:
            if cancelled and cancelled():raise ValueError('Перенос отменён.')
            fade=t<start+settings['fade_in'] or t>end-settings['fade_out']
            if t<=start or t>=end or (not fade and settings['weight']==100):
                corrections.append(0.)
                continue
            c.currentTime(t,update=True)
            weight=c.getAttr(layer+'.weight')
            height=min(heights(shapes).values())-floor
            if not math.isfinite(height):raise ValueError('Не удалось проверить высоту стоп на переходе.')
            before.append((height,t))
            corrections.append(_lift(height,weight,unit,limit))
        if not any(corrections):return {}
        saved={}
        for row in rows:
            node=edit._control(layer,row)
            changes=[]
            for i,t in enumerate(row.get('times',times)):
                dy=_sample(corrections,primary,t)
                if not dy:continue
                matrix=c.getAttr(node+'.parentInverseMatrix[0]',time=t)
                if len(matrix)==1:matrix=matrix[0]
                changes.append([i,[dy*a for a in matrix[4:7]]])
            if not changes:continue
            saved[row['curves'][0]]=changes
            curves=[edit._curve(layer,node+'.translate'+axis) for axis in 'XYZ']
            raw=[edit._read(curve)[1] for curve in curves]
            edit._write_keys(curves,shifted(row,raw,saved),raw)
        info['shifts']=edit._pack(saved)
        info['samples']=sum(v>0 for v in corrections)
        info['before_mm']=10.*min(before)[0]/unit
        corrected=[]
        for i,dy in enumerate(corrections):
            if not dy:continue
            if cancelled and cancelled():raise ValueError('Перенос отменён.')
            c.currentTime(primary[i],update=True)
            low=min(heights(shapes).values())-floor
            corrected.append((low,primary[i]))
        lowest,frame=min(corrected)
        if not math.isfinite(lowest) or lowest<min(before)[0]-.01*unit:
            raise ValueError('Риг не допускает поправку высоты. Проверьте привязку перемещения таза.')
        info.update(after_mm=10.*lowest/unit,frame=frame)
        return info
    finally:
        if muted:c.setAttr(layer+'.mute',True)
        c.currentTime(previous,update=True)
