"""Humanoid semantics independent of character names; no motion-specific offsets."""
import re
import maya.cmds as c
from .adapter import motion_profiles as mp

REQUIRED=('pelvis','head','upperarm.l','lowerarm.l','hand.l','upperarm.r','lowerarm.r','hand.r','thigh.l','calf.l','foot.l','thigh.r','calf.r','foot.r')


def canonical(role):
    role=re.sub(r'\.m$','',role)
    role=re.sub(r'(thumb|index|middle|ring|pinky)finger',r'\1',role)
    role=re.sub(r'^hand(thumb|index|middle|ring|pinky)',r'\1',role)
    role=re.sub(r'^toes(?=\.)','ball',role)
    return role


def normalize(profile):
    entries={}
    last=max([int(m.group(1) or 0) for r in profile['entries'] for m in [re.fullmatch(r'spine(\d*)(?:\.m)?',r)] if m]+[0])
    for role,entry in profile['entries'].items():
        key=canonical(role)
        if key=='chest':key='spine'+str(last+1)
        if key in entries:raise ValueError('Неоднозначное соответствие костей: '+key)
        entries[key]=dict(entry,role=key,part=mp.part(key))
    profile['entries']=entries
    return profile


def joint_candidates(root):
    """Identify only unique names below this explicit root, without modifying Maya."""
    from .skeleton_names import alias
    joints=([root] if c.nodeType(root)=='joint' else [])+(c.listRelatives(root,ad=True,type='joint',fullPath=True) or [])
    entries={}
    ambiguous=set()
    for node in joints:
        role=alias(node) or canonical(mp.semantic(mp.leaf(node)))
        if not (role in REQUIRED or re.fullmatch(r'(spine|neck)\d*|(?:clavicle|ball|(?:thumb|index|middle|ring|pinky)(?:\d+|_metacarpal))\.[lr]',role)):continue
        if role in entries:
            ambiguous.add(role)
        entries[role]=dict(role=role,source=node,target=node,part=mp.part(role),switch=None)
    for role in ambiguous:
        del entries[role]
    return entries,ambiguous,len(joints)


def skeleton(selected):
    root=c.ls(selected,long=True)[0]
    if c.nodeType(root)=='joint':
        while c.listRelatives(root,parent=True,type='joint',fullPath=True):root=c.listRelatives(root,parent=True,type='joint',fullPath=True)[0]
    entries,ambiguous,count=joint_candidates(root)
    if not count:
        raise ValueError('В выделении нет костей. Выберите главный контрол рига или корневую кость в Outliner. Для своего рига выберите общую группу костей и контролов и откройте «Профиль…».')
    if ambiguous:
        raise ValueError('В выбранной группе несколько скелетов: '+sorted(ambiguous)[0]+'. Выберите один корень.')
    missing=[r for r in REQUIRED if r not in entries]
    if len(missing)==len(REQUIRED):
        raise ValueError('Имена костей не распознаны. Выберите общую группу персонажа и откройте «Профиль…». Переименовывать кости не нужно.')
    if missing:raise ValueError('Не распознаны кости гуманоида: '+', '.join(missing)+'. Для незнакомых имён используйте профиль соответствий.')
    controls=[e['target'] for e in entries.values()]
    # A skeleton driven by a rig must be connected through its controls instead.
    for node in controls:
        for attr in ('rx','ry','rz'):
            plug=node+'.'+attr
            if c.getAttr(plug,lock=True):raise ValueError('Кость заблокирована: '+plug+'. Подключите управляющий риг.')
            incoming=c.listConnections(plug,s=True,d=False) or []
            if any(not(c.nodeType(n).startswith(('animBlendNode','animCurve'))) for n in incoming):raise ValueError('Кость управляется ригом: '+node+'. Выберите группу контролов.')
    profile=dict(root=root,kind='humanoid_skeleton',entries=entries,controls=controls,placements=[],ambiguous=[],quadruped=False,limbs={})
    build_limbs(profile)
    from .neutral_pose import bind_values
    profile['neutral_values']=bind_values(profile)
    return profile


def build_limbs(profile):
    entries=profile['entries']
    for side in ('l','r'):
        for limb,roles in [('arm',('upperarm','lowerarm','hand')),('leg',('thigh','calf','foot'))]:
            chain=[entries[r+'.'+side] for r in roles]
            # Permit twist joints between the main joints, but never cross branches.
            for a,b in zip(chain,chain[1:]):
                if not b['source'].startswith(a['source']+'|'):raise ValueError('Неверная иерархия '+limb+'.'+side)
            profile['limbs'][limb+'.'+side]=dict(joints=[e['source'] for e in chain],controls=[e['target'] for e in chain],switch=None,contact=limb=='leg',label=limb+'.'+side,point=chain[-1]['source'])


def inspect(selected):
    from .custom_profile import find
    saved=find(selected)
    if saved:return saved
    try:p=mp.profile(selected)
    except Exception:p=None
    if p and p.get('kind') in ('mha','howler','advanced_skeleton'):return normalize(p)
    return skeleton(selected)
