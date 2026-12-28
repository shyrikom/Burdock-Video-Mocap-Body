"""Portable, explicit FK correspondences. JSON contains data, never commands."""
import json,math
import maya.cmds as c
from .adapter import motion_profiles as mp
from .character_profiles import REQUIRED,build_limbs

ATTRIBUTE='mhaHumanoidProfile'
CHANNELS=('translateX','translateY','translateZ','rotateX','rotateY','rotateZ')
TRANSLATION=CHANNELS[:3]


def blocked_channels(node, channels):
    result = []
    for attr in channels:
        plug = node+'.'+attr
        if not c.objExists(plug) or c.getAttr(plug,lock=True) or not c.getAttr(plug,keyable=True):
            result.append(plug)
            continue
        incoming = c.listConnections(plug,s=True,d=False) or []
        if any(not c.nodeType(n).startswith(('animBlendNode','animCurve')) for n in incoming):
            result.append(plug)
    return result


def relative(root,node):
    if not node.startswith('|'):node=c.ls(node,long=True)[0]
    if node==root:return '.'
    if not node.startswith(root+'|'):raise ValueError('Узел вне группы персонажа: '+node)
    return '|'.join(x.rsplit(':',1)[-1] for x in node[len(root)+1:].split('|'))


def resolve(root,path):
    if path=='.':return root
    matches=[n for n in c.listRelatives(root,ad=True,fullPath=True) or [] if relative(root,n)==path]
    if len(matches)!=1:raise ValueError('Нет однозначного узла в выбранном персонаже: '+path)
    return matches[0]


def encode(profile,values):
    root=profile['root'];rows={}
    for role,e in profile['entries'].items():
        if not e.get('target'):continue
        rows[role]=dict(joint=relative(root,e['source']),control=relative(root,e['target']))
        if e.get('switch'):
            node,attr=e['switch'].rsplit('.',1);rows[role]['switch']=[relative(root,node),attr]
    neutral=[]
    for plug,value in values.items():
        node,attr=plug.rsplit('.',1);neutral.append([relative(root,node),attr,value])
    data = dict(schema=1,mode='humanoid_fk',entries=rows,neutral=neutral)
    if profile.get('motion_control'):
        data['motion_control'] = relative(root,profile['motion_control'])
    return data


def decode(root,data):
    if data.get('schema')!=1 or data.get('mode')!='humanoid_fk':raise ValueError('Это не профиль гуманоида Reference.')
    root=c.ls(root,long=True)[0];entries={};values={};index={'.':[root]}
    for n in c.listRelatives(root,ad=True,fullPath=True) or []:index.setdefault(relative(root,n),[]).append(n)
    def lookup(path):
        found=index.get(path,[])
        if len(found)!=1:raise ValueError('Нет однозначного узла в выбранном персонаже: '+path)
        return found[0]
    for role,row in data['entries'].items():
        joint=lookup(row['joint']);control=lookup(row['control'])
        if c.nodeType(joint)!='joint':raise ValueError('Нужна деформирующая кость: '+joint)
        blocked = blocked_channels(control, CHANNELS[3:])
        if blocked:raise ValueError('Недоступно вращение: '+', '.join(blocked))
        switch=None
        if row.get('switch'):
            node,attr=row['switch'];switch=lookup(node)+'.'+attr
            if not c.objExists(switch):raise ValueError('Не найден переключатель FK: '+switch)
        entries[role]=dict(role=role,source=joint,target=control,part=mp.part(role),switch=switch)
    missing=[r for r in REQUIRED if r not in entries]
    if missing:raise ValueError('Заполните обязательные строки: '+', '.join(missing))
    targets=[e['target'] for e in entries.values()]
    if len(targets)!=len(set(targets)):raise ValueError('Один контрол назначен нескольким костям.')
    pelvis = entries['pelvis']['target']
    motion = lookup(data['motion_control']) if data.get('motion_control') else pelvis
    if motion != pelvis and motion in targets:
        raise ValueError('Контрол перемещения уже назначен другой части тела: '+motion)
    blocked = blocked_channels(motion, TRANSLATION)
    if data.get('motion_control') and blocked:
        raise ValueError('Для переноса траектории укажите контрол с доступными Translate X, Y и Z. '
                         'Недоступные каналы: '+', '.join(blocked))
    for node,attr,value in data['neutral']:
        if not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('Некорректная нейтральная поза.')
        plug=lookup(node)+'.'+attr
        if not c.objExists(plug) or c.getAttr(plug,lock=True) or not c.getAttr(plug,keyable=True):raise ValueError('Недоступен канал нейтральной позы: '+plug)
        if c.getAttr(plug,type=True) not in ('double','doubleAngle','doubleLinear','float','long','short','byte','bool','enum'):raise ValueError('Нейтральная поза требует числовые каналы.')
        values[plug]=value
    for control in targets:
        if any(control+'.rotate'+a not in values for a in 'XYZ'):raise ValueError('Сначала запомните нейтральную позу для всех контролов.')
    if motion != pelvis:
        if any(motion+'.'+a not in values for a in TRANSLATION):
            raise ValueError('Запомните нейтральную позу с выбранным контролом перемещения.')
        targets.append(motion)
    p=dict(root=root,kind='custom_humanoid',entries=entries,neutral_values=values,controls=targets,placements=[],ambiguous=[],quadruped=False,limbs={})
    if motion != pelvis:p['motion_control']=motion
    build_limbs(p)
    return p


def find(selected):
    selected=c.ls(selected,long=True)[0];matches=[]
    for node in c.ls(type='network') or []:
        if not c.objExists(node+'.'+ATTRIBUTE):continue
        roots=c.listConnections(node+'.character',s=True,d=False) or []
        if len(roots)!=1:continue
        root=c.ls(roots[0],long=True)[0]
        if selected==root or selected.startswith(root+'|'):matches.append((len(root),root,node))
    if not matches:return None
    _,root,node=max(matches)
    return decode(root,json.loads(c.getAttr(node+'.'+ATTRIBUTE)))


def attach(root,data):
    profile=decode(root,data)
    from .adapter import operation_transaction
    with operation_transaction('Reference Humanoid Profile',ensure_undo=True,restore_layers=True):
        existing=[n for n in c.listConnections(root+'.message',s=False,d=True,type='network') or [] if c.objExists(n+'.'+ATTRIBUTE)]
        if existing:c.delete(existing)
        node=c.createNode('network',name='MHA_Reference_HumanoidProfile#')
        c.addAttr(node,ln=ATTRIBUTE,dt='string');c.setAttr(node+'.'+ATTRIBUTE,json.dumps(data),type='string')
        c.addAttr(node,ln='character',at='message');c.connectAttr(root+'.message',node+'.character')
        c.select(root,r=True)
    return profile
