"""Invalidate only owned pose-layer evaluation after Maya Undo/Redo.

Maya 2023/2025 can retain the previous blend output after an undo chunk creates
and removes temporary animation layers. Keys, connections and weights are
correct, but the output stays cached until the graph is dirtied. No key or
attribute values are changed by these callbacks.
"""
import json
_CALLBACKS=[]

def refresh(*unused):
 import maya.cmds as c
 try:
  for layer in c.ls(type='animLayer') or []:
   if not c.objExists(layer+'.mhaReferenceData'):continue
   data=json.loads(c.getAttr(layer+'.mhaReferenceData'))
   if data.get('mode')!='poses':continue
   nodes=c.animLayer(layer,q=True,blendNodes=True) or []
   if nodes:c.dgdirty(nodes)
 except (RuntimeError,ValueError):
  # Maya may emit events while a scene is being destroyed.
  pass

def ensure():
 if _CALLBACKS:return
 import maya.api.OpenMaya as om
 for event in ('Undo','Redo'):_CALLBACKS.append(om.MEventMessage.addEventCallback(event,refresh))

def remove():
 import maya.api.OpenMaya as om
 for callback in _CALLBACKS:om.MMessage.removeCallback(callback)
 _CALLBACKS[:]=[]
