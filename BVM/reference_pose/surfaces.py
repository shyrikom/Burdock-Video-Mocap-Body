"""Semantic closed surfaces for local collision diagnostics.

Caps close skin cuts at joint bases. Query distal skin, not the artificial cap.
These are vertex containment tests, not complete triangle intersection tests.
"""
import numpy as np
from reference_pose.grip import closed_mesh
def region_mesh(vertices,faces,ids):
 ids=np.asarray(ids);lookup=np.full(len(vertices),-1);lookup[ids]=np.arange(len(ids));f=lookup[faces];f=f[(f>=0).all(axis=1)]
 mesh=closed_mesh(vertices[ids],f);mesh.metadata['source_vertex_ids']=ids
 return mesh
def digit_parts(skin,vertices):
 meshes=[];query=[]
 for k in range(5):
  cols=list(range(1,5)) if k==0 else list(range(k*5+1,k*5+5))
  ids=np.flatnonzero(skin.weights[:,cols].sum(1)>.5);meshes.append(region_mesh(vertices,skin.faces,ids));query.append(np.flatnonzero(skin.weights[:,cols[-2:]].sum(1)>.8))
 return meshes,query
