"""Evaluate hand/face skin and apply bounded free-arm corrections to the new layer."""
import math

from .arm_clearance import directions, plan, prepare, protected
from .sole_surface import weighted_regions


def _head_faces(mesh, vertices, om):
    selected=set(vertices)
    counts, ids=mesh.getVertices()
    indices=[]
    offset=0
    for face,n in enumerate(counts):
        if all(i in selected for i in ids[offset:offset+n]):
            indices.append(face)
        offset+=n
    return om.MIntArray(indices)


def _intersects(hand,head,patches,unit,om):
    """Require paired hits on the actual head skin, excluding an open neck.

    A convex test alone overestimates a jaw and can needlessly move an
    intentional guard. Require two independent ray axes, then test
    the extent of the overlap in arm_clearance.face_turn().
    """
    if not hand or not head:
        return False
    candidates=hand
    for i in (1,0,2):
        lo=min(p[i] for p in head)
        hi=max(p[i] for p in head)
        candidates=[p for p in candidates if lo<=p[i]<=hi]
        if not candidates:
            return False
    directions=[om.MFloatVector(*v) for v in ((1,0,0),(0,0,1),(0,1,0))]
    for patch in patches:
        mesh,indices=patch[:2]
        if len(patch)==2:
            patch.append(_head_faces(mesh,indices,om))
        if not patch[2]:
            continue
        grid=mesh.autoUniformGridParams()
        inverse=mesh.dagPath().inclusiveMatrixInverse()
        # A fingertip can be the only vertex entering the skin. A coarse
        # stride here misses it precisely at release on a large open hand.
        for p in candidates:
            origin=om.MFloatPoint(om.MPoint(p/unit)*inverse)
            inside=0
            for i,direction in enumerate(directions):
                hits=mesh.allIntersections(origin,direction,om.MSpace.kObject,1.e5,True,
                    faceIds=patch[2],idsSorted=True,accelParams=grid)
                if hits and len(hits[1])%2==0 and sum(v>0 for v in hits[1])%2:
                    inside+=1
                if i==1 and inside!=1:
                    break
            if inside>=2:
                return True
    return False


def apply(layer, target, meta, start, end, fps, floor, cancelled, held=()):
    """Operate only on fully keyed FK arms. Do not change controls or layer membership."""
    if floor is None or not meta.get('source_frames'):
        return {}
    import maya.cmds as c
    import maya.api.OpenMaya as om
    from .layer_edit import _curve
    from .support_fk import SupportWriter
    from .adapter import RigError

    arms={s:target['limbs'].get('arm.'+s) for s in 'lr'}
    if not all(arms.values()):
        return {}
    def tree(node):
        return {node,*(c.listRelatives(node,ad=True,type='joint',fullPath=True) or [])}
    def mat(node):
        return c.xform(node,q=True,ws=True,matrix=True)
    def check():
        if cancelled():
            raise ValueError('Перенос отменён.')
    def at(t):
        check()
        c.currentTime(t,update=True)

    unit=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit())
    head=target['entries']['head']['source']
    groups={'head':tree(head)}
    # A head-only mask can leave the jaw open at a blend between the
    # skull and upper neck. Include just that junction in the ray tests.
    # Keep the original head silhouette for the amount of correction.
    parent=head.rpartition('|')[0]
    if parent and any(role.startswith('neck') and item.get('source')==parent
                      for role,item in target['entries'].items()):
        groups['jaw']=groups['head']|{parent}
    channels={}
    for s,limb in arms.items():
        if s in held or len(limb['controls'])!=3:
            continue
        plugs=[limb['controls'][0]+'.rotate'+a for a in 'XYZ']
        if all(c.getAttr(p,keyable=True) and not c.getAttr(p,lock=True) and _curve(layer,p) for p in plugs):
            channels[s]=plugs
            groups[s]=tree(limb['joints'][-1])
    if not channels:
        return {}
    regions={k:[] for k in groups}
    for name,ids in weighted_regions(groups):
        mesh=om.MFnMesh(om.MSelectionList().add(name).getDagPath(0))
        for k,indices in ids.items():
            regions[k].append([mesh,indices])
    rows={s:[] for s in channels if regions[s]}
    if not rows:
        return {}
    blocked={s:protected(meta,start,end,fps,s) for s in rows}
    normals=directions(om)
    radii={}
    for i,t in enumerate(range(start,end+1)):
        at(t)
        cache={}
        def points(group):
            values=[]
            for mesh,indices,*_ in regions[group]:
                if id(mesh) not in cache:
                    cache[id(mesh)]=mesh.getPoints(om.MSpace.kWorld)
                world=cache[id(mesh)]
                for index in indices:
                    v=world[index]
                    values.append(om.MVector(v.x,v.y,v.z)*unit)
            return values
        skull=om.MVector(*mat(head)[12:15])
        sh={s:mat(arm['joints'][0]) for s,arm in arms.items()}
        for s,track in rows.items():
            joint,elbow,wrist=arms[s]['joints']
            h=om.MVector(*sh[s][12:15])
            w=om.MVector(*mat(wrist)[12:15])
            hand=face=None
            if not blocked[s][i]:
                if s not in radii:
                    palm=points(s)
                    head_points=points('head')
                    radii[s]=(max((p-w).length() for p in palm)*1.25,
                              max(((p-skull).length() for p in head_points),default=0.)*1.25)
                else:
                    palm=head_points=None
                reach,size=radii[s]
                if w.y-floor<reach+unit or (w-skull).length()<reach+size+unit:
                    palm=palm or points(s)
                    if min(p.y for p in palm)<floor-.12*unit:
                        hand=palm
                    if size and (w-skull).length()<reach+size+unit:
                        head_points=head_points or points('head')
                        if _intersects(palm,head_points,regions.get('jaw') or regions['head'],unit,om):
                            hand,face=palm,head_points
            track.append(dict(frame=t,shoulder=h,other=om.MVector(*sh['r' if s=='l' else 'l'][12:15]),
                              matrix=sh[s],elbow=om.MVector(*mat(elbow)[12:15]),wrist=w,hand=hand,head=face,
                              values=[c.getAttr(p) for p in channels[s]]))
            prepare(track[-1],blocked[s][i],floor,unit,normals,om)
    writer=SupportWriter(layer)
    report={}
    for side,track in rows.items():
        check()
        if not any(row['candidate'] for row in track):
            continue
        limb=arms[side]
        shoulder,elbow,wrist=limb['joints']
        control=limb['controls'][0]
        corrections=plan(track,blocked[side],fps,floor,unit,check)
        samples=[]
        touched=[]
        try:
            for row,change in zip(track,corrections):
                if not change:
                    continue
                kind,axis,angle=change
                t=row['frame']
                at(t)
                turn=om.MQuaternion(angle,axis)
                h=row['shoulder']
                transform=om.MTransformationMatrix(om.MMatrix(row['matrix']))
                transform.setTranslation(om.MVector(),om.MSpace.kTransform)
                desired=om.MTransformationMatrix(transform.asMatrix()*turn.asMatrix())
                desired.setTranslation(h,om.MSpace.kTransform)
                goal=list(desired.asMatrix())
                touched.append(row)
                writer.rotate_joint(t,control,shoulder,goal,.0005)
                # Verify both FK descendants. A space switch or independent
                # wrist invalidates the rigid swing, even with a solved shoulder.
                for node,k in ((elbow,'elbow'),(wrist,'wrist')):
                    expected=h+(row[k]-h).rotateBy(turn)
                    if (om.MVector(*mat(node)[12:15])-expected).length()>.025*unit:
                        raise ValueError('Положение запястья зависит от другого контрола.')
                item=dict(frame=t,kind=kind,angle=round(math.degrees(angle),3))
                if kind=='floor' and row['hand']:
                    cache={}
                    low=min(p.y for p in points(side))
                    item.update(before_mm=round(10*(min(p.y for p in row['hand'])-floor)/unit,3),
                                after_mm=round(10*(low-floor)/unit,3))
                    if item['after_mm'] < -.5:
                        raise ValueError('Кисть не удалось поднять над полом.')
                samples.append(item)
        except (ValueError,RigError):
            check()
            # Only this arm, on the new layer. Nothing else in the scene is
            # included in the recovery. Preserve the captured gesture.
            for row in touched:
                at(row['frame'])
                writer.restore_rotation(row['frame'],control,row['values'])
            report[side]=dict(review=True,frames=[r['frame'] for r in track if r['candidate']])
        else:
            missed=[r['frame'] for r,fix in zip(track,corrections) if not fix and r['candidate']]
            if samples or missed:
                report[side]=dict(samples=samples,review=bool(missed),frames=missed)
    return report
