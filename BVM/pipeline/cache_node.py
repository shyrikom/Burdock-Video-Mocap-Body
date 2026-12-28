"""Temporary export-only node. Alembic delivery does not depend on this plugin."""
import json
import os
from pathlib import Path
import struct

import maya.api.OpenMaya as om

DATA=None
POINT=struct.Struct('<3f')


class MeshSequence(om.MPxNode):
    ID=om.MTypeId(0x0013B7F1)
    @staticmethod
    def creator():return MeshSequence()
    @staticmethod
    def initialize():
        u=om.MFnUnitAttribute();MeshSequence.time=u.create('inputTime','it',u.kTime,0);MeshSequence.addAttribute(MeshSequence.time)
        t=om.MFnTypedAttribute();MeshSequence.output=t.create('outMesh','out',om.MFnData.kMesh);t.writable=False;t.storable=False;MeshSequence.addAttribute(MeshSequence.output);MeshSequence.attributeAffects(MeshSequence.time,MeshSequence.output)
    def compute(self, plug, block):
        if plug != self.output:
            return om.kUnknownParameter
        seconds = block.inputValue(self.time).asTime().asUnits(om.MTime.kSeconds)
        vertices, frame_bytes, frame_count, counts, indices, fps = DATA
        index = max(0, min(frame_count-1, (seconds-1/24)*fps))
        lo = int(index)
        amount = index-lo
        first = POINT.iter_unpack(vertices[lo*frame_bytes:(lo+1)*frame_bytes])
        if amount > 1e-8 and lo+1 < frame_count:
            second = POINT.iter_unpack(vertices[(lo+1)*frame_bytes:(lo+2)*frame_bytes])
            points = [tuple(a+(b-a)*amount for a, b in zip(point, next_point))
                      for point, next_point in zip(first, second)]
        else:
            points = list(first)
        data = om.MFnMeshData().create()
        om.MFnMesh().create(om.MPointArray(points), counts, indices, parent=data)
        block.outputValue(self.output).setMObject(data)
        block.setClean(plug)
def maya_useNewAPI():pass
def initializePlugin(obj):
    global DATA
    folder = Path(os.environ['MHA_EXPORT_DIR'])
    meta = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    faces = json.loads((folder/'topology.json').read_text(encoding='utf-8'))
    vertices = memoryview(Path(os.environ['MHA_EXPORT_VERTICES']).read_bytes())
    frame_count = len(meta['source_frames'])
    if not frame_count or not vertices or len(vertices) % (frame_count * POINT.size):
        raise ValueError('Invalid vertex sample dimensions')
    frame_bytes = len(vertices)//frame_count
    indices = [index for face in faces for index in face]
    if not indices or min(indices) < 0 or max(indices) >= frame_bytes//POINT.size:
        raise ValueError('Mesh topology does not match the vertex samples')
    DATA = (vertices, frame_bytes, frame_count, list(map(len, faces)), indices, meta['fps'])
    om.MFnPlugin(obj,'Burdock Video Mocap','0.32.0').registerNode('mhaExportMeshSequence',MeshSequence.ID,MeshSequence.creator,MeshSequence.initialize)
def uninitializePlugin(obj):om.MFnPlugin(obj).deregisterNode(MeshSequence.ID)
