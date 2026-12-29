"""Explicit biped aliases for bare joints. Never infer a side by world position."""
import re

_CENTRE = {'hips':'pelvis','pelvis':'pelvis','hip':'pelvis','head':'head'}
_SIDES = {
    'upperarm':'upperarm','arm':'upperarm','lowerarm':'lowerarm','forearm':'lowerarm',
    'elbow':'lowerarm','wrist':'hand','hand':'hand','upleg':'thigh','upperleg':'thigh',
    'thigh':'thigh','hip':'thigh','lowerleg':'calf','calf':'calf','shin':'calf',
    'leg':'calf','knee':'calf','foot':'foot','ankle':'foot','toebase':'ball',
    'toe':'ball','toe0':'ball','toes':'ball','ball':'ball','clavicle':'clavicle',
    'collar':'clavicle','scapula':'clavicle',
}


def alias(name):
    name = name.rsplit('|',1)[-1].rsplit(':',1)[-1]
    name = re.sub(r'^(?:mixamorig\d*|bip\d+|j_bip|def[-_]|jnt[-_]|joint[-_]|cc_base_)[ ._-]*','',name,flags=re.I)
    name = re.sub(r'[ ._-](?:joint|jnt)$','',name,flags=re.I)
    name = re.sub(r'^c[ ._-]','',name,flags=re.I)
    key = re.sub('[ ._-]','',name.lower())
    if key in _CENTRE:
        return _CENTRE[key]
    chain = re.fullmatch(r'(spine|neck)(\d*)',key)
    if chain:
        return chain[1]+(str(int(chain[2])) if chain[2] else '')
    # Avoid treating the first letter of lowerarm or leg as a side.
    m = re.fullmatch(r'(left|right)[ ._-]*(.+)',name,re.I)
    if not m:
        m = re.fullmatch(r'([lr])[ ._-]+(.+)',name,re.I) or re.fullmatch(r'([LRlr])([A-Z].+)',name)
    if m:
        marker,body = m.groups()
    else:
        m = re.fullmatch(r'(.+?)[ ._-]+(left|right|l|r)',name,re.I) or re.fullmatch(r'(.+[a-z])([LR])',name)
        if not m:
            return None
        body,marker = m.groups()
    part = re.sub('[ ._-]','',body.lower())
    # Rigify metarigs and deform-only FBX exports use f_index.01.L.
    if re.fullmatch(r'f(?:index|middle|ring|pinky|little)0*[123]', part):
        part = part[1:]
    metacarpal = re.fullmatch(r'(?:hand)?(index|middle|ring|pinky)metacarpal', part)
    if metacarpal:
        return metacarpal[1]+'_metacarpal.'+marker[0].lower()
    # Character Creator abbreviates the middle finger as Mid1, Mid2, Mid3.
    part = re.sub(r'^mid(?=0*[1-3]$)', 'middle', part)
    digit = re.fullmatch(r'(?:hand)?(thumb|index|middle|ring|pinky|little)(?:finger)?0*([123])',part)
    if digit:
        name = 'pinky' if digit[1]=='little' else digit[1]
        return name+digit[2]+'.'+marker[0].lower()
    # 3ds Max Biped uses Finger0, Finger01, Finger02 for the thumb.
    bip = re.fullmatch(r'finger([0-4])([12]?)',part)
    if bip:
        return ('thumb','index','middle','ring','pinky')[int(bip[1])]+str(1+int(bip[2] or 0))+'.'+marker[0].lower()
    if part=='shoulder' and len(marker)>1:
        part='clavicle'
    role = _SIDES.get(part)
    if role:
        return role+'.'+marker[0].lower()
    return None


def _under(child, parent):
    return child.startswith(parent + '|')


def resolve(joints, fallback):
    """Map full paths only where names and joint ancestry agree.

    Never merge two characters, guess which arm is left or select a joint
    from iteration order. Twist and helper nodes may occur inside a chain.
    """
    from collections import defaultdict

    by_parent = defaultdict(set)
    for node in joints:
        by_parent[node.rsplit('|', 1)[0]].add(node.rsplit('|', 1)[-1].rsplit(':', 1)[-1])
    labels = {n: n.rsplit('|', 1)[-1].rsplit(':', 1)[-1] for n in joints}
    soma = set()
    for n, label in labels.items():
        if label == 'Hips' and all(side+'Leg' in by_parent[n] for side in ('Left', 'Right')):
            if all(any(labels[child] == side+'Leg' and side+'Shin' in by_parent[child]
                       and child.rsplit('|', 1)[0] == n for child in joints) for side in ('Left', 'Right')):
                soma.add(n)

    groups = defaultdict(list)
    for node, label in labels.items():
        role = alias(label) or fallback(node)
        if any(_under(node, root) for root in soma):
            if label in ('LeftLeg', 'RightLeg'):
                role = 'thigh.' + label[0].lower()
            m = re.fullmatch(r'(Left|Right)Hand(Index|Middle|Ring|Pinky)([1-4])', label)
            if m:
                suffix = '_metacarpal' if m[3] == '1' else str(int(m[3])-1)
                role = m[2].lower() + suffix + '.' + m[1][0].lower()
            if label == 'Chest':
                role = 'spine3'
        if label == 'Root_M' and {'Hip_L', 'Hip_R'} <= by_parent[node]:
            role = 'pelvis'
        if re.fullmatch(r'pelvis|head|(?:spine|neck)\d*|(?:upperarm|lowerarm|hand|thigh|calf|foot|ball|clavicle|(?:thumb|index|middle|ring|pinky)(?:[123]|_metacarpal))\.[lr]', role):
            groups[role].append(node)

    # A Rigify human metarig labels its pelvis, spine, neck and head
    # spine through spine.006. Require the seven direct links, symmetric
    # thigh and shoulder branches and a face under the tip. This also
    # works after Maya has replaced the dots with underscores.
    if not groups.get('head') and not groups.get('pelvis'):
        chain = [groups.get('spine' + suffix, []) for suffix in ('', '1', '2', '3', '4', '5', '6')]
        if all(len(link) == 1 for link in chain) and not any(
                v for k, v in groups.items() if k.startswith('neck')):
            bones = [link[0] for link in chain]

            def named(node, stem):
                return re.sub(r'^DEF[-_]', '', labels[node]).replace('_', '.') == stem

            shoulders = [j for j in joints if j.rsplit('|', 1)[0] == bones[3]
                         and any(named(j, 'shoulder.'+side) for side in ('L','R'))]
            if (named(bones[0], 'spine')
                    and all(named(b, 'spine.%03d' % i) and b.rsplit('|', 1)[0] == bones[i-1]
                            for i, b in enumerate(bones[1:], 1))
                    and all(any(j.rsplit('|', 1)[0] == bones[0] and named(j, 'thigh.'+side.upper())
                                for j in groups.get('thigh.'+side, ())) for side in ('l', 'r'))
                    and len(shoulders) == 2
                    and all(any(named(j, 'shoulder.'+side.upper())
                                and any(_under(a, j) for a in groups.get('upperarm.'+side, ()))
                                for j in shoulders) for side in ('l', 'r'))
                    and any(j.rsplit('|', 1)[0] == bones[6] and named(j, 'face') for j in joints)):
                for i, role in ((0, 'pelvis'), (4, 'neck1'), (5, 'neck2'), (6, 'head')):
                    groups[role] = groups.pop('spine' + (str(i) if i else ''))
                for j in shoulders:
                    side = labels[j][-1].lower()
                    if j in groups['upperarm.'+side]:
                        groups['upperarm.'+side].remove(j)
                    if not groups.get('clavicle.'+side):
                        groups['clavicle.'+side] = [j]

    # The common hip parent also owns the spine. On Character Creator rigs
    # a second joint named Pelvis is a child used by the legs alone.
    def viable(root):
        return all(any(_under(n, root) for n in groups.get(role, ()))
                   for role in ('head', 'upperarm.l', 'upperarm.r', 'thigh.l', 'thigh.r'))

    # An exported metarig can start at spine rather than pelvis. Confirm
    # that the bone is a branch point for both legs and a numbered spine.
    # A solitary spine or a generic scene root is not a pelvis.
    if not groups.get('pelvis'):
        for node in groups.get('spine', ())[:]:
            if (viable(node) and any(_under(child, node) for child in groups.get('spine1', ()))
                    and not any(_under(thigh, child) for child in groups.get('spine1', ())
                                for side in ('.l', '.r') for thigh in groups.get('thigh'+side, ()))):
                groups['spine'].remove(node)
                groups['pelvis'].append(node)
    owners = [n for n in groups.get('pelvis', ()) if viable(n)]
    if len(owners) == 1:
        root = owners[0]
        groups['pelvis'] = [root]
        for role, nodes in list(groups.items()):
            if role != 'pelvis':
                groups[role] = [n for n in nodes if _under(n, root)]

    # In Character Creator the two NeckTwist nodes can be the entire
    # structural neck. Do not pick a twist helper beside a real neck.
    if len(owners) == 1 and len(groups.get('head', [])) == 1:
        head = groups['head'][0]
        trunk = [n for n in joints if _under(n, root) and _under(head, n)]
        if not any(nodes for k, nodes in groups.items() if k.startswith('neck')):
            neck = [n for n in trunk if re.fullmatch(r'(?:CC_Base_)?NeckTwist0[12]', labels[n])]
            neck.sort(key=len)
            if len(neck) == 2 and labels[neck[0]].endswith('01') and labels[neck[1]].endswith('02'):
                groups['neck1'], groups['neck2'] = [neck[0]], [neck[1]]
        first = groups.get('spine1', [])
        if not groups.get('spine') and len(first) == 1:
            waist = [n for n in trunk if labels[n] in ('CC_Base_Waist', 'Waist') and _under(first[0], n)]
            if len(waist) == 1:
                groups['spine'] = waist

    # Keep only paths that actually reach a hand or a foot. An IK helper
    # with the same role on a disconnected branch cannot be the calf.
    for side in ('.l', '.r'):
        # Shoulder_L is an arm on AdvancedSkeleton, but the clavicle on
        # rigs with a second, explicitly named upper arm below it.
        arms = groups.get('upperarm'+side, [])
        if len(arms) > 1 and not groups.get('clavicle'+side):
            shoulders = [node for node in arms if 'shoulder' in labels[node].lower()
                         and any(_under(child, node) and alias(labels[child]) == 'upperarm'+side
                                 for child in arms)]
            if len(shoulders) == 1:
                arms.remove(shoulders[0])
                groups['clavicle'+side] = shoulders
        for first, middle, last in (('upperarm', 'lowerarm', 'hand'), ('thigh', 'calf', 'foot')):
            keys = [k+side for k in (first, middle, last)]
            if not all(groups.get(k) for k in keys):
                continue
            a, b, c = [groups[k] for k in keys]
            mids = [m for m in b if any(_under(m, x) for x in a) and any(_under(z, m) for z in c)]
            if mids:
                groups[keys[0]] = [x for x in a if any(_under(m, x) for m in mids)]
                groups[keys[1]] = mids
                groups[keys[2]] = [z for z in c if any(_under(z, m) for m in mids)]
        for opt, anchor in (('clavicle', 'upperarm'), ('ball', 'foot')):
            role = opt+side
            if len(groups.get(role, ())) < 2 or len(groups.get(anchor+side, ())) != 1:
                continue
            n = groups[anchor+side][0]
            possible = [p for p in groups[role] if (_under(n, p) if opt == 'clavicle' else _under(p, n))]
            if opt == 'ball':
                # foot -> ball -> toe is one chain, not two feet.
                possible = [p for p in possible if not any(_under(p, a) for a in possible)]
            groups[role] = possible
        for role in list(groups):
            if not role.endswith(side) or not re.match(r'^(thumb|index|middle|ring|pinky)', role):
                continue
            if len(groups[role]) > 1 and len(groups.get('hand'+side, ())) == 1:
                groups[role] = [n for n in groups[role] if _under(n, groups['hand'+side][0])]

    resolved = {r: ns[0] for r, ns in groups.items() if len(ns) == 1}
    ambiguous = {r: sorted(ns) for r, ns in groups.items() if len(ns) > 1}
    return resolved, ambiguous
