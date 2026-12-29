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


def _advanced_limbs(profile):
    """Take anatomical endpoints from AdvancedSkeleton's FK/IK switches.

    A deformation hierarchy may have multiple twist or roll joints between
    the shoulder, elbow and wrist or between the hip, knee and ankle. Their
    array indices are unrelated to the indices of the three FK controls.
    """
    if profile.get('quadruped'):
        return
    from collections import defaultdict
    by_name = defaultdict(list)
    for joint in c.listRelatives(profile['root'], ad=True, type='joint', fullPath=True) or []:
        by_name[mp.leaf(joint)].append(joint)
    controls = defaultdict(list)
    for node in profile['controls']:
        controls[mp.leaf(node)].append(node)
    entries = profile['entries']
    for key, limb in profile['limbs'].items():
        part, side = key.split('.')
        if part not in ('arm', 'leg') or side not in ('l', 'r') or not limb.get('switch'):
            continue
        switch = limb['switch'].rsplit('.', 1)[0]
        attrs = [switch+'.'+name+'Joint' for name in ('start', 'middle', 'end')]
        if not all(c.objExists(plug) for plug in attrs):
            continue
        suffix = '_'+side.upper()
        names = [mp.leaf(c.getAttr(plug) or '') for plug in attrs]
        names = [n if n.endswith(suffix) else n+suffix for n in names]
        if any(len(by_name[n]) > 1 or len(controls['FK'+n]) > 1 for n in names):
            raise SelectionError('ambiguous_joint',
                                 'На одну роль подходят несколько костей. Выберите один риг или задайте соответствие в «Профиль…».'
                                 + ' ' + key, key)
        if any(not by_name[n] or not controls['FK'+n] for n in names):
            continue
        bones = [by_name[n][0] for n in names]
        fk = [controls['FK'+n][0] for n in names]
        if not all(b.startswith(a+'|') for a, b in zip(bones, bones[1:])):
            continue
        roles = ('upperarm', 'lowerarm', 'hand') if part == 'arm' else ('thigh', 'calf', 'foot')
        for role, joint, ctrl in zip(roles, bones, fk):
            role += '.'+side
            for old, entry in list(entries.items()):
                if old != role and entry.get('target') == ctrl:
                    del entries[old]
            entries[role] = dict(role=role, source=joint, target=ctrl,
                                 part=mp.part(role), switch=limb['switch'])
        point = None
        if part == 'leg':
            for role in ('ball.'+side, 'toes.'+side):
                if entries.get(role, {}).get('source', '').startswith(bones[-1]+'|'):
                    point = entries[role]['source']
                    break
        limb.update(joints=bones, controls=fk, point=point or bones[-1])


def normalize(profile):
    if profile.get('kind') == 'advanced_skeleton':
        _advanced_limbs(profile)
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
    from .skeleton_names import resolve
    joints = ([root] if c.nodeType(root) == 'joint' else [])
    joints += c.listRelatives(root, ad=True, type='joint', fullPath=True) or []
    resolved, ambiguous = resolve(joints, lambda n: canonical(mp.semantic(mp.leaf(n))))
    entries = {role: dict(role=role, source=n, target=n, part=mp.part(role), switch=None)
               for role, n in resolved.items()}
    return entries, ambiguous, len(joints)


class SelectionError(ValueError):
    def __init__(self, code, message, role=''):
        self.code, self.role = code, role
        super().__init__(message)


def _preview(selected):
    node = selected
    while node:
        if mp.leaf(node) == 'Reference_Result' and c.objExists(node+'.resultFolder'):
            return True
        node = node.rsplit('|', 1)[0] if '|' in node else ''
    return False


def _covered_by(root, node):
    if node == root or node.startswith(root+'|'):
        return True
    parent, leaf = root.rsplit('|', 1)
    if mp.leaf(root) == 'Main':
        # AdvancedSkeleton places its deformation joints in a sibling of
        # MotionSystem. Do not present them again as a second character.
        prefix = leaf[:-len('Main')]
        actor, marker, _ = root.rpartition('|'+prefix+'MotionSystem|')
        return bool(marker and actor and node.startswith(actor+'|'+prefix+'DeformationSystem|'))
    return bool(parent and mp.leaf(root) == 'global_ctrl' and node.startswith(parent+'|'))


def alternatives():
    """Offer a choice, never silently switch artists to a different character."""
    candidates = []
    for name in ('Main', 'global_ctrl', 'Hips', 'pelvis', 'Root_M', 'CC_Base_Hip', 'Hip', 'mixamorig_Hips'):
        for node in c.ls(':'+name, '*:'+name, long=True, recursive=True, objectsOnly=True) or []:
            if node in candidates or _preview(node):
                continue
            if name in ('Main', 'global_ctrl'):
                if not c.objectType(node, isAType='transform'):
                    continue
                if name == 'Main' and '|MotionSystem|' not in node and ':MotionSystem|' not in node:
                    continue
            else:
                if c.nodeType(node) != 'joint' or any(c.getAttr(node+'.r'+v, lock=True) for v in 'xyz'):
                    continue
                if len(c.listRelatives(node, ad=True, type='joint') or ()) < len(REQUIRED)-1:
                    continue
                if any(c.nodeType(x).endswith('Constraint') for x in (c.listConnections(
                        node+'.rotate', source=True, destination=False) or [])):
                    continue
                if any(_covered_by(p, node) for p in candidates):
                    continue
            candidates.append(node)
    return candidates


def skeleton(selected):
    root=c.ls(selected,long=True)[0]
    if c.nodeType(root)=='joint':
        # An explicit pelvis selection must be able to isolate one actor
        # even if a shared parent joint is present above several actors.
        from .skeleton_names import alias
        while True:
            parents = c.listRelatives(root, parent=True, type='joint', fullPath=True)
            if not parents:
                break
            if alias(root) in ('pelvis', 'spine') or mp.leaf(root) == 'Root_M':
                local, _, _ = joint_candidates(root)
                if all(role in local for role in REQUIRED):
                    break
            root = parents[0]
    entries,ambiguous,count=joint_candidates(root)
    if not count:
        raise ValueError('В выделении нет костей. Выберите главный контрол рига или корневую кость в Outliner. Для своего рига выберите общую группу костей и контролов и откройте «Профиль…».')
    if ambiguous:
        if 'pelvis' in ambiguous:
            raise SelectionError('multiple_roots',
                                 'В группе несколько возможных корней. Выберите главный контрол одного персонажа или его таз в Outliner.',
                                 'pelvis')
        role = sorted(ambiguous)[0]
        paths = [node.rsplit('|', 1)[-1] for node in ambiguous[role][:3]]
        raise SelectionError('ambiguous_joint',
                             'На одну роль подходят несколько костей. Выберите один риг или задайте соответствие в «Профиль…».'
                             + ' ' + role + ' · ' + ', '.join(paths), role)
    missing=[r for r in REQUIRED if r not in entries]
    if len(missing)==len(REQUIRED):
        raise ValueError('Имена костей не распознаны. Выберите общую группу персонажа и откройте «Профиль…». Переименовывать кости не нужно.')
    if missing:raise ValueError('Не распознаны кости гуманоида: '+', '.join(missing)+'. Для незнакомых имён используйте профиль соответствий.')
    hip = entries['pelvis']['source']
    if any(not entries[role]['source'].startswith(hip+'|') for role in REQUIRED if role != 'pelvis'):
        raise SelectionError('mixed_chains',
                             'Кости относятся к разным веткам. Выберите один скелет или настройте профиль.')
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
    if _preview(selected):
        raise SelectionError('preview_selected',
                             'Выбран предпросмотр SOMA. Выберите главный контрол персонажа. Для ручного ретаргета откройте «Результаты» и создайте скелет с анимацией.')
    saved=find(selected)
    if saved:return saved
    try:p=mp.profile(selected)
    except Exception:p=None
    if p and p.get('kind') in ('mha','howler','advanced_skeleton'):return normalize(p)
    return skeleton(selected)
