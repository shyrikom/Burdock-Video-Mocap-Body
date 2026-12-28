"""Conservative anatomical visibility for image fitting, independent of time."""
import numpy as np

def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)

def upper_body(world):
 head=world[:,7];forward=head[:,:3,1];toward=unit(-head[:,:3,3])
 lateral=unit(world[:,10,:3,3]-world[:,11,:3,3])
 eye_normals=np.stack([unit(.8*forward+.6*lateral),unit(.8*forward-.6*lateral)],1)
 eyes=np.clip(((eye_normals*toward[:,None]).sum(-1)-.05)/.4,0,1)
 face=np.clip(((forward*toward).sum(-1)+.05)/.4,0,1)
 shoulder_axis=unit(world[:,13,:3,3]-world[:,41,:3,3]);toward_chest=unit(-world[:,4,:3,3]);facing=(shoulder_axis*toward_chest).sum(-1)
 shoulders=np.clip((np.stack([facing,-facing],1)+.35)/.35,0,1)
 return dict(eyes=eyes,face=face,shoulders=shoulders)

def face_landmark_consistency(xy):
 """Reject collapsed/profile detections masquerading as two visible eyes.

This is an observation weight, not a head orientation estimate. A profile
with only one resolved eye cannot constrain a frontal two-eye face fit.
 """
 eye=xy[:,1]-xy[:,2];axis=xy[:,31]-xy[:,0]
 eye_span=np.linalg.norm(eye,axis=-1);face_span=np.linalg.norm(axis,axis=-1)
 ratio=eye_span/np.maximum(face_span,1.)
 nonperpendicular=np.abs((eye*axis).sum(-1))/np.maximum(eye_span*face_span,1.)
 return np.clip((ratio-.35)/.4,0,1)*np.clip((.7-nonperpendicular)/.4,0,1)*np.clip((face_span-3)/4,0,1)
