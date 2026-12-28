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
