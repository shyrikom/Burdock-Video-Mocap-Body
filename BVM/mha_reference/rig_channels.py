"""Discover optional rig channels connected to the selected character."""
import re


FOOT_ALIASES = {
    'roll': ('roll','footroll'),
    'bank': ('bank','footbank','footrock','rock'),
    'toe_tap': ('toetap','toelift'),
    'heel_twist': ('heeltwist','heelspin'),
    'toe_twist': ('toetwist','toespin'),
}
HAND_ALIASES = {
    'fist': ('fist','handfist'),
    'spread': ('spread','fingerspread','handspread'),
    **{finger+'_curl': (finger+'curl',finger+'bend')
       for finger in ('thumb','index','middle','ring','pinky')},
}


def connected_controls(node, aliases):
    import maya.cmds as cmds
    candidates={}
    if not node:
        return candidates
    for attr in cmds.listAttr(node,k=True,ud=True) or []:
        normalized=re.sub(r'[^a-z0-9]','',attr.lower())
        plug=node+'.'+attr
        kind=cmds.getAttr(plug,type=True)
        if kind not in ('double','float','doubleAngle','doubleLinear'):
            continue
        if cmds.getAttr(plug,lock=True) or not cmds.getAttr(plug,settable=True):
            continue
        downstream=cmds.listConnections(plug,s=False,d=True,p=True,skipConversionNodes=True) or []
        # A key on a placeholder with no outgoing evaluation has no influence.
        if not downstream:
            continue
        for role,names in aliases.items():
            if normalized in names:
                candidates.setdefault(role,[]).append(dict(plug=plug,downstream=downstream))
    return {role:value[0] for role,value in candidates.items() if len(value)==1}


def foot_profiles(target):
    """Reuse the MHA, Howler and AdvancedSkeleton IK context where available."""
    from .adapter import resolve
    info={}
    for side in ('l','r'):
        key='leg.'+side
        if key not in target.get('limbs',{}):
            continue
        limb=target['limbs'][key]
        context=resolve(limb['controls'][-1])
        if context is None or context.get('switch')!=limb.get('switch'):
            continue
        channels=connected_controls(context.get('ik'),FOOT_ALIASES)
        if channels:
            info[key]=dict(ik=context['ik'],switch=context['switch'],
                           ik_value=context['maximum'],channels=channels)
    return info


def hand_profiles(target):
    """Look at the controlling settings node as well as the visible handle."""
    info={}
    for side in ('l','r'):
        key='arm.'+side
        limb=target.get('limbs',{}).get(key)
        if limb is None:
            continue
        switch=limb.get('switch')
        settings=switch.rsplit('.',1)[0] if switch else None
        hand=target.get('entries',{}).get('hand.'+side,{}).get('target')
        channels={}
        for node in dict.fromkeys((hand,settings)):
            channels.update(connected_controls(node,HAND_ALIASES))
        if channels:
            info[key]=channels
    return info
