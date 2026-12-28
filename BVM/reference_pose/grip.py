"""A two-hand contact primitive with native rigid joint rotations.

The interaction role (left palm over right fist) is explicit author input.
The image detector supplies motion evidence, not the hidden finger topology.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from reference_pose.contact import fk,normalize,between,two_bone

CHAINS=[[[16,17,18,19],[21,22,23,24],[26,27,28,29],[31,32,33,34],[36,37,38,39]],[[44,45,46,47],[49,50,51,52],[54,55,56,57],[59,60,61,62],[64,65,66,67]]]

def world_fk(p,t,d):
 return fk(np.concatenate([np.eye(3)[None],p]),d['offsets'],d['parents'],d['orient'],d['orient_parent_t'],t)

def set_world(p,w,j,r,d):
 relative=d['orient_parent_t'][j].T@(w[int(d['parents'][j]),:3,:3].T@r)@d['orient'][j].T
 p[j-1]=Rotation.from_matrix(relative).as_matrix()

def place_hand(p,t,d,side,target,rotation,reference_world=None):
 shoulder,elbow,wrist=(13,14,15) if side==0 else (41,42,43)
 w=world_fk(p,t,d);reference=w.copy() if reference_world is None else reference_world
 u,l,_,reached,_=two_bone(*w[[shoulder,elbow,wrist],:3,3],target,w[shoulder,:3,:3],w[elbow,:3,:3])
 set_world(p,w,shoulder,u,d);w=world_fk(p,t,d);set_world(p,w,elbow,l,d);w=world_fk(p,t,d)
 # Share axial rotation across the public forearm and native hand-driven
 # twist helpers. All-in-forearm produced an elbow bulge; all-in-hand folded
 # the wrist under the combined clasp bend and pronation. A bounded half
 # allocation keeps both ends below that extreme without changing endpoints.
 predicted=w[elbow,:3,:3]@reference[elbow,:3,:3].T@reference[wrist,:3,:3]
 delta=Rotation.from_matrix(rotation@predicted.T).as_quat();axis=normalize(w[wrist,:3,3]-w[elbow,:3,3]);angle=2*np.arctan2(delta[:3]@axis,delta[3]);angle=(angle+np.pi)%(2*np.pi)-np.pi
 angle=np.clip(angle*.5,-np.pi/3,np.pi/3)
 set_world(p,w,elbow,Rotation.from_rotvec(axis*angle).as_matrix()@w[elbow,:3,:3],d);w=world_fk(p,t,d)
 set_world(p,w,wrist,rotation,d)
 return float(np.linalg.norm(reached-target))

def curl_from_rest(p,t,d,side,angles):
 """Right-fist primitive calibrated for this native skeleton reference."""
 if side!=1:raise ValueError('Left wrapper must retain observed metacarpal directions')
 wr=[15,43][side];w=world_fk(p,t,d)
 across=normalize(w[CHAINS[side][1][0],:3,3]-w[CHAINS[side][4][0],:3,3])
 # Right-hand hinge sign is calibrated in the native reference; do not mirror
 # it blindly to an independently oriented left-hand skeleton.
 axis=across
 # Keep the observed metacarpals. Resetting them to identity changes the
 # native palm shape and invalidates the wrist-to-MCP orientation fit.
 for k,chain in enumerate(CHAINS[side][1:]):
  mcp=chain[0];parent=int(d['parents'][mcp]);forward=normalize(w[mcp,:3,3]-w[parent,:3,3]);hinge=normalize(axis-forward*(axis@forward))
  for h,j in enumerate(chain[:-1]):
   w=world_fk(p,t,d);pa=int(d['parents'][j]);child=chain[h+1];incoming=normalize(w[j,:3,3]-w[pa,:3,3]);desired=Rotation.from_rotvec(hinge*np.deg2rad(angles[k][h])).apply(incoming)
   set_world(p,w,j,between(w[child,:3,3]-w[j,:3,3],desired)@w[j,:3,:3],d)

class HandSkin:
 """Small LBS proxy for optimizing hand surfaces; full SOMA validates output."""
 def __init__(self,folder,d,side):
  names=json.loads((folder/'joint_names.json').read_text());skin_names=json.loads((folder/'skin_joint_names.json').read_text())
  weights=np.load(folder/'skinning.npz')['weights'];bind=np.load(folder/'bind_cache.npz');rest=bind['rest'][0];bw=bind['bind'][0]
  wr=[15,43][side];js=np.arange(wr,wr+25);cols=np.array([skin_names.index(names[j]) for j in js]);total=weights[:,cols].sum(axis=1)
  self.ids=np.flatnonzero(total>.65);self.joints=js
  self.weights=weights[self.ids][:,cols];self.weights/=self.weights.sum(axis=1,keepdims=True)
  self.local=np.einsum('jab,vb->jva',np.linalg.inv(bw[cols]),np.c_[rest[self.ids],np.ones(len(self.ids))])[:,:,:3]
  faces=np.array(json.loads((folder/'topology.json').read_text()));lookup=np.full(len(rest),-1);lookup[self.ids]=np.arange(len(self.ids));f=lookup[faces];self.faces=f[(f>=0).all(axis=1)]
 def vertices(self,w):
  xyz=np.einsum('jab,jvb->jva',w[self.joints,:3,:3],self.local)+w[self.joints,None,:3,3]
  return np.einsum('vj,jva->va',self.weights,xyz)

def _closed_mesh_uncached(vertices,faces):
 import trimesh
 mesh=trimesh.Trimesh(vertices,faces,process=False)
 edges=mesh.edges_sorted;unique,counts=np.unique(edges,axis=0,return_counts=True);boundary=unique[counts==1];cap_rings=[]
 if len(boundary):
  # Each connected boundary component is a wrist ring. Cap separately.
  remaining=set(map(tuple,boundary.tolist()));caps=[];v=list(vertices)
  while remaining:
   edge=remaining.pop();component=set(edge);changed=True
   while changed:
    changed=False
    for e in list(remaining):
     if component.intersection(e):component.update(e);remaining.remove(e);changed=True
   cap_rings.append(list(component));ring=boundary[np.all(np.isin(boundary,list(component)),axis=1)];center=len(v);v.append(np.mean(vertices[cap_rings[-1]],axis=0));caps.extend([[int(a),int(b),center] for a,b in ring])
  mesh=trimesh.Trimesh(v,np.vstack([faces,caps]),process=False)
 mesh.fix_normals(multibody=True)
 if mesh.volume<0:mesh.invert()
 assert mesh.is_watertight,'Hand surface must be closed for collision distances'
 mesh.metadata['cap_rings']=cap_rings
 return mesh

_HAND_SURFACE_TOPOLOGY={}

def closed_mesh(vertices,faces):
 """Reuse wrist caps and winding; only vertex positions vary across frames.

 The uncached constructor is retained as an independent reference. Rebuilding
 adjacency and traversing every face for each pose was unnecessary work.
 """
 import trimesh
 faces=np.asarray(faces);vertices=np.asarray(vertices)
 key=(len(vertices),faces.shape,faces.dtype.str,faces.tobytes())
 cached=_HAND_SURFACE_TOPOLOGY.get(key)
 if cached is None:
  mesh=_closed_mesh_uncached(vertices,faces);rings=mesh.metadata['cap_rings']
  _HAND_SURFACE_TOPOLOGY[key]=(mesh.faces.copy(),rings)
  return mesh
 triangles,rings=cached
 v=np.vstack([vertices,*[vertices[ring].mean(axis=0,keepdims=True) for ring in rings]]) if rings else vertices
 mesh=trimesh.Trimesh(v,triangles.copy(),process=False)
 if mesh.volume<0:mesh.invert()
 mesh.metadata['cap_rings']=rings
 return mesh
