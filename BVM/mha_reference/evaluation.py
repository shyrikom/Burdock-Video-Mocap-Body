"""Evaluate temporary retarget graphs synchronously, preserving Maya settings."""
from contextlib import contextmanager
from functools import wraps


@contextmanager
def explicit_keys():
    """Bake values without Maya's interactive Preserve Curve Shape setting.

    On an override layer Maya can report three successful setKeyframes but
    keep Y and Z at zero after X creates the rotation curves. Even insert=False
    is insufficient. Use MGlobal so the temporary change never enters Undo.
    """
    from maya.api.OpenMaya import MGlobal
    name = 'keySetPreserveCurveShape'
    previous = MGlobal.optionVarIntValue(name) if MGlobal.optionVarExists(name) else 0
    if not previous:
        yield
        return
    try:
        MGlobal.setOptionVarValue(name, 0)
        yield
    finally:
        MGlobal.setOptionVarValue(name, previous)


def synchronous(function):
 @wraps(function)
 def run(*args,**kwargs):
  import maya.cmds as c
  mode=c.evaluationManager(q=True,mode=True)[0]
  try:
   c.evaluationManager(mode='off')
   with explicit_keys():
    return function(*args,**kwargs)
  finally:
   c.evaluationManager(mode=mode)
 return run
