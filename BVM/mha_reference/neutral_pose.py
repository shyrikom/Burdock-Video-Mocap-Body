"""Rest calibration for controls and skinned humanoid skeletons."""
import maya.cmds as c
import maya.api.OpenMaya as om
from .adapter import retarget_pose as rp

TRANSFORM_CHANNELS = ('translateX','translateY','translateZ','rotateX','rotateY','rotateZ')


class MissingNeutral(ValueError):
    code = 'bind_pose'

    def __init__(self, root):
        self.root = root
        super().__init__('Кости распознаны. Для переноса нужна нейтральная поза. Поставьте персонажа в A- или T-позу, нажмите «Запомнить нейтраль», затем «Применить профиль».')


def unanimated_values(profile):
    """A joint-only hierarchy with no input animation can use its authored rest transforms."""
    ancestors = set()
    for node in profile['controls']:
        path = node
        while path:
            ancestors.add(path)
            path = path.rsplit('|',1)[0]
    inputs = (*TRANSFORM_CHANNELS,'scaleX','scaleY','scaleZ','offsetParentMatrix')
    for node in ancestors:
        if any(c.listConnections(node+'.'+channel,source=True,destination=False) for channel in inputs):
            return None
    return {node+'.'+channel:c.getAttr(node+'.'+channel)
            for node in profile['controls'] for channel in TRANSFORM_CHANNELS}


def bind_values(profile):
    """Recover rest transforms from skinCluster bindPreMatrix, including jointOrient.

    Never assume zero Euler rotations are a bind pose. Only temporary helpers are
    written here; the target, its keys and its skin bind data remain untouched.
    """
    bound={}
    # bindPreMatrix, dagPose and xform(matrix=...) all store centimetres.
    # Maya converts to the UI unit when reading the helper's channels.
    for skin in c.ls(type='skinCluster') or []:
        for index in c.getAttr(skin+'.matrix',multiIndices=True) or []:
            source=c.listConnections('%s.matrix[%d]'%(skin,index),s=True,d=False) or []
            if len(source)!=1:continue
            node=c.ls(source[0],long=True)[0]
            if node not in profile['controls'] and not any(n.startswith(node+'|') for n in profile['controls']):continue
            matrix=list(om.MMatrix(c.getAttr('%s.bindPreMatrix[%d]'%(skin,index))).inverse())
            if node in bound and max(abs(a-b) for a,b in zip(bound[node],matrix))>1e-3:raise ValueError('Разные bind-позы у мешей: '+node)
            bound[node]=matrix
    # A plain Maya skeleton can have an authored bind dagPose without a skinCluster.
    missing=[n for n in profile['controls'] if n not in bound]
    if missing:
        poses = set()
        for node in missing:
            poses.update(c.dagPose(node,query=True,bindPose=True) or [])
        alternatives = {}
        for pose in poses:
            for index in c.getAttr(pose+'.members',multiIndices=True) or []:
                members = c.listConnections(f'{pose}.members[{index}]',source=True,destination=False) or []
                if len(members)!=1:
                    continue
                paths = c.ls(members[0],long=True) or []
                if len(paths)!=1:
                    continue
                node = paths[0]
                if node in bound or not any(control==node or control.startswith(node+'|') for control in missing):
                    continue
                matrix = c.getAttr(f'{pose}.worldMatrix[{index}]')
                if matrix is None:
                    continue
                matrix = list(matrix)
                if node in alternatives and max(abs(a-b) for a,b in zip(matrix,alternatives[node]))>1e-3:
                    raise ValueError('Разные bind-позы в скелете: '+node)
                alternatives[node] = matrix
        bound.update(alternatives)
        missing=[n for n in profile['controls'] if n not in bound]
    if missing and not bound:
        rest = unanimated_values(profile)
        if rest is not None:
            return rest
    if missing:
        raise MissingNeutral(profile['root'])
    values={};helper=None;selection=c.ls(sl=True,long=True) or [];undo=c.undoInfo(q=True,state=True)
    try:
        c.undoInfo(stateWithoutFlush=False)
        helper=c.createNode('joint',name='MHA_Reference_BindTemporary')
        for node in profile['controls']:
            parent=(c.listRelatives(node,p=True,fullPath=True) or [None])[0]
            if parent and parent not in bound:
                if c.listConnections(parent+'.rotate',s=True,d=False) or c.listConnections(parent+'.translate',s=True,d=False):raise ValueError('Нет bind-позы анимированного родителя: '+parent)
            parent_matrix=bound.get(parent,c.xform(parent,q=True,ws=True,matrix=True) if parent else list(om.MMatrix()))
            local=om.MMatrix(bound[node])*om.MMatrix(parent_matrix).inverse()
            for attr in ('jointOrient','rotateAxis','rotateOrder','segmentScaleCompensate'):
                value=c.getAttr(node+'.'+attr)
                if isinstance(value,list):c.setAttr(helper+'.'+attr,*value[0])
                else:c.setAttr(helper+'.'+attr,value)
            c.xform(helper,objectSpace=True,matrix=list(local))
            for attr in TRANSFORM_CHANNELS:
                values[node+'.'+attr]=c.getAttr(helper+'.'+attr)
    finally:
        if helper and c.objExists(helper):c.delete(helper)
        if selection:c.select(selection,r=True)
        else:c.select(clear=True)
        c.undoInfo(stateWithoutFlush=undo)
    return values


def mp_leaf(n):return n.rsplit('|',1)[-1]


def defaults(profile):
    return dict(profile['neutral_values']) if 'neutral_values' in profile else rp.defaults(profile)

def snapshot(profile,canonical=False,sole_shapes=()):
    if canonical:
        raise ValueError('Reference calibrates from the stored rest pose; position-only T-pose straightening is disabled.')
    values=defaults(profile);layer=None;frame=c.currentTime(q=True)
    static={p:c.getAttr(p) for p in values if not c.listConnections(p,s=True,d=False)}
    try:
        layer=c.animLayer('MHA_CalibrationTemporary',override=True)
        for plug,value in values.items():
            c.animLayer(layer,e=True,attribute=plug)
            c.setKeyframe(plug,time=frame,value=value,animLayer=layer,inTangentType='linear',outTangentType='linear')
        c.currentTime(frame,update=True)
        nodes=list(profile['controls'])+[e['source'] for e in profile['entries'].values()]+[limb['point'] for limb in profile['limbs'].values()]
        result = dict(root=profile['root'],uuid=c.ls(profile['root'],uuid=True)[0],kind=profile['kind'],
                      transforms=rp.read(nodes),canonical_arms=False)
        if sole_shapes:
            from .sole_surface import heights
            result['floor'] = min(heights(sole_shapes).values())
            from .sole_surface import remember_floor
            remember_floor(profile,sole_shapes,result['floor'])
        return result
    finally:
        if layer and c.objExists(layer):c.delete(layer)
        for plug,value in static.items():
            if not c.listConnections(plug,s=True,d=False):c.setAttr(plug,value)
        if profile['controls']:
            c.dgdirty(profile['controls'])
        c.currentTime(frame,update=True)
