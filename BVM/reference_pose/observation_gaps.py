"""Offline, bounded repair of missing rotation observations.

The observed mask remains authoritative; an inferred sample never becomes a
detector observation. Long gaps and unbounded gaps require another strategy.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def bridge_short_gaps(rotations,channels,observed,max_missing=2):
 rotations=np.asarray(rotations,dtype=float).copy()
 channels=[np.asarray(c,dtype=float).copy() for c in channels]
 observed=np.asarray(observed,dtype=bool)
 if len(observed)!=len(rotations) or any(len(c)!=len(observed) for c in channels):raise ValueError('Mismatched sequence lengths')
 good=np.flatnonzero(observed)
 for i in np.flatnonzero(~observed):
  left=good[good<i];right=good[good>i]
  if not len(left) or not len(right):raise ValueError('Unbounded observation gap')
  lo,hi=left[-1],right[0]
  if hi-lo-1>max_missing:raise ValueError('Observation gap exceeds allowed duration')
  a=(i-lo)/(hi-lo)
  rotations[i]=np.stack([Slerp([lo,hi],Rotation.from_matrix([rotations[lo,j],rotations[hi,j]]))([i]).as_matrix()[0] for j in range(rotations.shape[1])])
  for c in channels:c[i]=(1-a)*c[lo]+a*c[hi]
 return rotations,channels,~observed
