"""Add a portable native preview and keyed skeleton without replacing a scene."""
import json,math,gzip
from pathlib import Path

def import_result(folder,start=1,set_range=True,show_bones=False):
    import maya.cmds as c
    from .maya_plugin import load_command
    load_command()
    raw=c.mhaReferenceImport(json.dumps(dict(folder=str(folder),start=start,set_range=set_range,show_bones=show_bones)))
    return json.loads(''.join(raw) if isinstance(raw,list) else raw)


def import_skeleton(folder, start=1, set_range=True):
    import maya.cmds as c
    from .maya_plugin import load_command
    load_command()
    options = dict(folder=str(folder), start=start, set_range=set_range, skeleton_only=True)
    raw = c.mhaReferenceImport(json.dumps(options))
    return json.loads(''.join(raw) if isinstance(raw, list) else raw)


def _camera_matrix(pose):
    rotation, position = pose['rotation'], pose['position']
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation) or len(position) != 3:
        raise ValueError('Неверный формат координат камеры референса.')
    if not all(math.isfinite(v) for row in rotation for v in row) or not all(math.isfinite(v) for v in position):
        raise ValueError('Некорректные значения координат камеры референса.')
    return [rotation[col][row] if row<3 and col<3 else position[col] if row==3 and col<3
            else int(row==col) for row in range(4) for col in range(4)]


def _build_result(folder,start=1,set_range=True,show_bones=False,skeleton_only=False):
    if skeleton_only:
        from .take_skeleton import build
        return build(folder, start, set_range)
    import maya.cmds as c
    import maya.api.OpenMaya as om
    import maya.api.OpenMayaAnim as oma
    folder=Path(folder);meta=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    if not (folder/'mesh.abc').is_file():raise ValueError('Кэш меша ещё не готов.')
    with gzip.open(folder/'skeleton.json.gz','rt',encoding='utf-8') as stream:data=json.load(stream)
    matrices=data['matrices'];parents=data['parents'];N=len(matrices)
    cm=meta['camera']
    camera_matrix=_camera_matrix(cm)
    camera_path=cm.get('path')
    if camera_path is not None:
        if len(camera_path)!=N:
            raise ValueError('Количество кадров камеры и движения не совпадает.')
        camera_path=[_camera_matrix(pose) for pose in camera_path]
    unit=om.MTime.uiUnit();fps=om.MTime(1,om.MTime.kSeconds).asUnits(unit);end=start+(N-1)*fps/meta['fps']
    selected=c.ls(selection=True,long=True) or [];time=c.currentTime(q=True);auto=c.autoKeyframe(q=True,state=True);namespace=c.namespaceInfo(currentNamespace=True);i=1
    while c.namespace(exists='MHA_Ref_%03d'%i):i+=1
    ns='MHA_Ref_%03d'%i
    try:
        c.autoKeyframe(state=False);c.namespace(add=ns);c.namespace(set=ns);group=c.group(empty=True,name='Reference_Result');c.addAttr(group,ln='resultFolder',dt='string');c.setAttr(group+'.resultFolder',str(folder),type='string')
        c.loadPlugin('AbcImport',quiet=True);before=set(c.ls(long=True));c.AbcImport(str(folder/'mesh.abc'),mode='import');created=set(c.ls(long=True))-before
        roots=[n for n in created if c.nodeType(n)=='transform' and not c.listRelatives(n,parent=True)];abc=[n for n in created if c.nodeType(n)=='AlembicNode']
        # AbcImport can print a file error yet return normally. Do not create
        # an empty "success" group with a skeleton and a ground plane.
        meshes=[shape for root in roots
                for shape in (c.listRelatives(root,ad=True,fullPath=True,type='mesh') or [])]
        if not meshes or (N > 1 and not abc) or not any(c.polyEvaluate(shape, vertex=True) for shape in meshes):
            raise ValueError('Maya не смогла прочитать mesh.abc. Проверьте, что папка result целиком скопирована из одного захвата.')
        for root in roots:
            c.parent(root,group)
        # API time curves use seconds for output; input keys use the scene unit.
        for reader in abc:
            for plug in c.listConnections(reader+'.time',s=True,d=False,p=True) or []:c.disconnectAttr(plug,reader+'.time')
            curve=c.createNode('animCurveTT',name='Reference_Time');c.setKeyframe(curve,time=start,value=fps/24,inTangentType='linear',outTangentType='linear');c.setKeyframe(curve,time=end,value=(1/24+(N-1)/meta['fps'])*fps,inTangentType='linear',outTangentType='linear');c.connectAttr('time1.outTime',curve+'.input');c.connectAttr(curve+'.output',reader+'.time')
        material=c.shadingNode('lambert',asShader=True,name='Preview_Material');c.setAttr(material+'.color',.42,.64,.75,type='double3');sg=c.sets(renderable=True,noSurfaceShader=True,empty=True,name='Preview_SG');c.connectAttr(material+'.outColor',sg+'.surfaceShader')
        for mesh in c.listRelatives(group,allDescendents=True,fullPath=True,type='mesh') or []:c.sets(mesh,e=True,forceElement=sg)
        skeleton=c.group(empty=True,name='Editable_Skeleton',parent=group);joints=[]
        times=om.MTimeArray([om.MTime(start+k*fps/meta['fps'],unit) for k in range(N)])
        for j,name in enumerate(meta['names']):
            parent=joints[int(parents[j])] if int(parents[j])>=0 else skeleton
            joint=c.createNode('joint',name=name,parent=parent);joints.append(joint);c.setAttr(joint+'.radius',.7 if meta['mode']=='body' else .16);c.setAttr(joint+'.segmentScaleCompensate',False)
            values=[];previous=None
            for k in range(N):
                matrix=matrices[k][j];transform=om.MTransformationMatrix(om.MMatrix(matrix));angles=transform.rotation(asQuaternion=True).asEulerRotation()
                if previous is not None:angles=angles.closestSolution(previous)
                previous=angles;values.append(matrix[12:15]+[angles.x,angles.y,angles.z])
            for channel,attr in enumerate(['translateX','translateY','translateZ','rotateX','rotateY','rotateZ']):
                curve=c.createNode('animCurveTL' if channel<3 else 'animCurveTA',name=name+'_'+attr);selection=om.MSelectionList();selection.add(curve);fn=oma.MFnAnimCurve(selection.getDependNode(0));fn.addKeys(times,om.MDoubleArray([row[channel] for row in values]),oma.MFnAnimCurve.kTangentLinear,oma.MFnAnimCurve.kTangentLinear);c.connectAttr('time1.outTime',curve+'.input');c.connectAttr(curve+'.output',joint+'.'+attr)
        c.setAttr(skeleton+'.visibility',show_bones)
        camera,shape=c.camera(name='Reference_Camera');camera=c.parent(camera,group)[0]
        selection=om.MSelectionList();selection.add(camera)
        om.MFnTransform(selection.getDagPath(0)).setTransformation(om.MTransformationMatrix(om.MMatrix(camera_matrix)))
        if camera_path:
            values=[];previous=None
            for matrix in camera_path:
                transform=om.MTransformationMatrix(om.MMatrix(matrix))
                angles=transform.rotation(asQuaternion=True).asEulerRotation()
                if previous is not None:angles=angles.closestSolution(previous)
                previous=angles;values.append(matrix[12:15]+[angles.x,angles.y,angles.z])
            for channel,attr in enumerate(('translateX','translateY','translateZ','rotateX','rotateY','rotateZ')):
                curve=c.createNode('animCurveTL' if channel<3 else 'animCurveTA',name='Reference_Camera_'+attr)
                selection=om.MSelectionList();selection.add(curve);fn=oma.MFnAnimCurve(selection.getDependNode(0))
                fn.addKeys(times,om.MDoubleArray([row[channel] for row in values]),oma.MFnAnimCurve.kTangentLinear,oma.MFnAnimCurve.kTangentLinear)
                c.connectAttr('time1.outTime',curve+'.input');c.connectAttr(curve+'.output',camera+'.'+attr)
        c.setAttr(shape+'.nearClipPlane',.1);c.setAttr(shape+'.farClipPlane',100000)
        if cm['orthographic']:c.setAttr(shape+'.orthographic',True);c.setAttr(shape+'.orthographicWidth',cm['width'])
        else:c.setAttr(shape+'.horizontalFilmAperture',36/25.4);c.setAttr(shape+'.focalLength',cm['focal_mm']);c.setAttr(shape+'.verticalFilmAperture',36/25.4*meta['image_size'][1]/meta['image_size'][0])
        c.setAttr(shape+'.displayResolution',True)
        if meta['floor']:
            cm_to_scene=om.MDistance(1,om.MDistance.kCentimeters).asUnits(om.MDistance.uiUnit());extent=max(500,max(b-a for a,b in zip(*meta['bounds']))*2)*cm_to_scene;floor=c.polyPlane(name='Ground_Preview',width=extent,height=extent,subdivisionsX=20,subdivisionsY=20,constructionHistory=False)[0];floor=c.parent(floor,group)[0];c.setAttr(floor+'.overrideEnabled',True);c.setAttr(floor+'.overrideDisplayType',2);c.setAttr(floor+'.translateY',-.02*cm_to_scene)
        if set_range:c.playbackOptions(minTime=start,maxTime=end,animationStartTime=start,animationEndTime=end)
        result=dict(namespace=ns,group=group,camera=camera,skeleton=skeleton,start=start,end=end,source_fps=meta['fps'],scene_fps=fps)
    finally:
        c.namespace(set=namespace);c.autoKeyframe(state=auto);c.currentTime(time,edit=True)
        if selected:c.select(selected,replace=True)
        else:c.select(clear=True)
    return result

def look_through(camera):
    import maya.cmds as c
    panel=c.getPanel(withFocus=True)
    if c.getPanel(typeOf=panel)!='modelPanel':
        panels=c.getPanel(type='modelPanel');visible=c.getPanel(visiblePanels=True);panel=next((p for p in panels if p in visible),panels[0] if panels else None)
    if panel:c.lookThru(panel,camera)
