"""Resolve a finger direction and roll from a stable palm transverse axis.

Unlike a fresh shortest-arc swing from the rest direction, a two-axis frame
remains well-defined when a flexing phalanx points opposite its rest axis.
Bone endpoints are preserved. A degenerate transverse axis uses the previous
frame's transverse direction, then a deterministic orthogonal fallback.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from reference_pose.contact import between

def frame(direction,transverse,previous=None,max_roll_step=None):
 x=np.asarray(direction,float);x=x/np.linalg.norm(x)
 y=np.asarray(transverse,float)-x*np.dot(transverse,x)
 transported=None
 if previous is not None:
  transported=between(previous[:,0],x)@previous[:,1]
  transported-=x*np.dot(transported,x);transported/=np.linalg.norm(transported)
  if np.linalg.norm(y)<.15:y=transported.copy()
 if np.linalg.norm(y)<1e-5:
  helper=np.eye(3)[np.argmin(abs(x))];y=helper-x*np.dot(helper,x)
 y/=np.linalg.norm(y)
 if transported is not None:
  # The transverse line has two signs. Choose the continuous branch and
  # bound residual roll; the observed primary bone direction stays exact.
  if np.dot(y,transported)<0:y=-y
  angle=np.arctan2(np.dot(x,np.cross(transported,y)),np.dot(transported,y))
  if max_roll_step is not None:angle=np.clip(angle,-max_roll_step,max_roll_step)
  y=Rotation.from_rotvec(x*angle).apply(transported)
 z=np.cross(x,y)
 return np.column_stack([x,y,z])

def orient_finger(rest_direction,desired_direction,rest_transverse,desired_transverse,rest_rotation,previous=None,max_roll_step=None):
 desired=frame(desired_direction,desired_transverse,previous,max_roll_step)
 return desired@frame(rest_direction,rest_transverse).T@rest_rotation,desired
