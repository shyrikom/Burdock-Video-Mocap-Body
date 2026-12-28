"""Estimate floor height from stationary shoes in a rotation-compensated image."""
import numpy as np
from reference_pose.automatic_support import runs


def estimate(xy,scores,world,proxy,normal,fps):
    scale=np.median(np.linalg.norm(xy[:,5]-xy[:,11],axis=-1))*3
    span=max(5,round(.20*fps))
    patches=xy[:,[[15,17,19],[16,20,22]]]
    samples=[]
    locations=[]
    held=np.zeros((*patches.shape[:2],2),bool)
    for side,(foot,toe) in enumerate(((70,71),(75,76))):
        reliable=scores[:,[15+side,17+3*side,19+3*side]].min(1)>2.
        heel,tip=proxy[side]
        def heights(ids,joint):
            rot=world[:,joint,:3,:3]
            return np.min(ids@(rot.swapaxes(1,2)@normal[...,None]),axis=1)[:,0]+world[:,joint,:3,3]@normal
        sole=np.minimum(heights(heel,foot),heights(tip,toe))
        for lo in range(len(xy)-span+1):
            sl=slice(lo,lo+span)
            if not reliable[sl].all():continue
            traj=patches[sl,side]
            span_px=np.linalg.norm(np.ptp(traj,axis=0),axis=-1)
            if span_px[0]>.094*scale:continue
            quiet=span_px[1:]<max(2.,.026*scale)
            quiet &= np.linalg.norm(traj[:,1:]-traj[:,:1],axis=-1).max(0)<.23*scale
            if not quiet.any():continue
            if np.median(traj[:,0,1]-patches[sl,1-side,0,1])<-.045*scale:continue
            if np.median(np.linalg.norm(traj[:,0]-patches[sl,1-side,0],axis=-1))<.085*scale:continue
            held[sl,side]|=quiet
        for marker in (0,1):
            for a,b in runs(~held[:,side,marker]):
                if a<2 or b+2>len(xy) or b-a>2 or not reliable[a:b].all():
                    continue
                trajectory=patches[a-2:b+2,side,marker+1]
                if np.linalg.norm(np.ptp(trajectory,axis=0)) < .041*scale:
                    held[a:b,side,marker]=True
                elif marker==0 and a>=3 and b+3<=len(xy):
                    # A shoe rotating on its ball can move its visible tip even
                    # while loaded. Require two established toe placements and
                    # a continuous image path, with no intervening lift.
                    if not (held[a-3:a,side,0].all() and held[b:b+3,side,0].all()):
                        continue
                    path=patches[a-1:b+1,side,1]
                    shoe=patches[a-2:b+2,side,2]-trajectory
                    length=np.median(np.linalg.norm(shoe,axis=1))
                    travel=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
                    if (travel<min(.075*scale,.88*length) and
                            path[:,1].min()>=min(path[0,1],path[-1,1])-.01*scale and
                            np.min(shoe[:,1])<-.024*scale):
                        held[a:b,side,0]=True
        for a,b in runs(held[:,side].any(1)):
            samples.append(np.median(sole[a:b]))
            locations.append(np.median(patches[a:b,side,0],axis=0))
    # Independent placements must agree about the plane. A hovering shoe or
    # strong camera translation cannot establish that on a single exposure.
    if len(samples)<2 or np.ptp(samples)>.22:return None
    if np.linalg.norm(np.ptp(locations,axis=0))<.12*scale:return None
    return float(np.median(samples)),held
